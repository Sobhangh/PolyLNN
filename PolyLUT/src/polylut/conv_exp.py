import itertools
from typing import Optional

import torch
import torch.nn as nn


EXP_TERM_KEEP_RATIO = 0.75


def _input_terms(fan_in: int, degree=7):
    """Exponential terms with random EXP_TERM_KEEP_RATIO% masking via streaming reservoir sampling."""
    # keep_ratio = float(EXP_TERM_KEEP_RATIO)
    # keep_ratio = max(0.0, min(1.0, keep_ratio))
    # total_terms = (1 << fan_in) - 1
    # if total_terms <= 0:
    #     return []

    # keep_count = max(1, int(round(total_terms * keep_ratio)))
    # reservoir = []
    # flat_idx = 0

    # for d in range(fan_in):
    #     for term in itertools.combinations(range(fan_in), d + 1):
    #         if len(reservoir) < keep_count:
    #             reservoir.append((flat_idx, term))
    #         else:
    #             j = int(torch.randint(0, flat_idx + 1, (1,)).item())
    #             if j < keep_count:
    #                 reservoir[j] = (flat_idx, term)
    #         flat_idx += 1

    # reservoir.sort(key=lambda x: x[0])
    # return [term for _, term in reservoir]

    # Exponential-all version:
    # return list(
    #     itertools.chain(
    #         *[list(itertools.combinations(range(fan_in), d + 1)) for d in range(fan_in)]
    #     )
    # )

    ##Original PolyLUT version (up to degree, with replacement):
    return list(
        itertools.chain(
            *[
                list(itertools.combinations_with_replacement(range(fan_in), d + 1))
                for d in range(degree)
            ]
        )
    )


def _poly_mask(fan_in: int, terms):
    """Build PolyLUT-style exponent mask used by x.unsqueeze(-2).pow(mask).prod(-1)."""
    mask = torch.zeros((len(terms), fan_in), dtype=torch.float32)
    for t, ks in enumerate(terms):
        for k in ks:
            mask[t, k] += 1.0
    return mask


class ExponentialPolyLayer(nn.Module):
    """Exponential polynomial layer using PolyLUT-style mask expansion."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        input_percent: float = 0.25,
        max_selected_features: int = 8,
        activation: str = "hardtanh",
    ) -> None:
        super().__init__()
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.input_percent = float(input_percent)
        self.max_selected_features = max(1, int(max_selected_features))
        self.activation = activation

        raw_selected = max(1, int(round(self.in_features * self.input_percent)))
        self.num_selected = min(raw_selected, self.in_features, self.max_selected_features)
        terms = _input_terms(self.num_selected)
        poly_mask = _poly_mask(self.num_selected, terms)
        self.register_buffer("poly_mask", poly_mask)
        self.num_terms = int(poly_mask.shape[0])

        self.poly_coeffs = nn.Parameter(torch.empty(self.out_features, self.num_terms))
        self.bias = nn.Parameter(torch.zeros(self.out_features))
        self.register_buffer("selected_indices", torch.empty(self.out_features, self.num_selected, dtype=torch.long))

        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.poly_coeffs, mean=0.0, std=0.05)
        self.bias.data.zero_()
        for i in range(self.out_features):
            self.selected_indices[i].copy_(torch.randperm(self.in_features)[: self.num_selected])

    def _apply_activation(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "sigmoid":
            return torch.sigmoid(x)
        if self.activation == "relu":
            return torch.relu(x)
        if self.activation == "tanh":
            return torch.tanh(x)
        if self.activation == "hardtanh":
            return torch.nn.functional.hardtanh(x)
        if self.activation == "identity":
            return x
        raise ValueError(f"Unsupported activation: {self.activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"Expected [batch, features], got {tuple(x.shape)}")

        selected = self.selected_indices.to(x.device)
        selected_x = x.unsqueeze(1).expand(-1, self.out_features, -1).gather(
            2, selected.unsqueeze(0).expand(x.shape[0], -1, -1)
        )
        monomials = selected_x.unsqueeze(dim=-2).pow(
            self.poly_mask.to(selected_x.device, dtype=selected_x.dtype)
        ).prod(dim=-1)
        z = torch.sum(
            monomials * self.poly_coeffs.to(selected_x.dtype).view(1, self.out_features, self.num_terms),
            dim=-1,
        ) + self.bias.view(1, -1)
        return self._apply_activation(z)


class TreePolyConv2d(nn.Module):
    """Tree-structured convolution layer using PolyLUT-style polynomial nodes."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        input_percent: float = 0.2,
        branch_count: int = 4,
        depth: int = 1,
        max_selected_features: int = 8,
        activation: str = "hardtanh",
    ) -> None:
        super().__init__()
        self.in_channels = int(in_channels)
        self.out_channels = int(out_channels)
        self.kernel_size = int(kernel_size)
        self.stride = int(stride)
        self.padding = int(padding)
        self.branch_count = int(branch_count)
        self.depth = int(depth)
        self.activation = activation

        if self.branch_count < 2:
            raise ValueError("branch_count must be >= 2")
        if self.depth < 1:
            raise ValueError("depth must be >= 1")

        self.num_leaves = self.branch_count ** self.depth
        patch_features = self.in_channels * self.kernel_size * self.kernel_size
        raw_selected = max(1, int(round(patch_features * float(input_percent))))
        self.num_inputs_per_leaf = min(raw_selected, patch_features, max(1, int(max_selected_features)))
        leaf_terms = _input_terms(self.num_inputs_per_leaf)
        leaf_poly_mask = _poly_mask(self.num_inputs_per_leaf, leaf_terms)
        self.register_buffer("leaf_poly_mask", leaf_poly_mask)
        self.num_leaf_terms = int(leaf_poly_mask.shape[0])

        self.leaf_poly_coeffs = nn.Parameter(
            torch.empty(self.out_channels, self.num_leaves, self.num_leaf_terms)
        )
        self.leaf_bias = nn.Parameter(torch.zeros(self.out_channels, self.num_leaves))

        self.num_internal_nodes = 0
        nodes = self.num_leaves
        while nodes > 1:
            self.num_internal_nodes += nodes // self.branch_count
            nodes //= self.branch_count

        tree_terms = _input_terms(self.branch_count)
        tree_poly_mask = _poly_mask(self.branch_count, tree_terms)
        self.register_buffer("tree_poly_mask", tree_poly_mask)
        self.num_tree_terms = int(tree_poly_mask.shape[0])

        self.tree_weights = nn.Parameter(
            torch.empty(self.out_channels, self.num_internal_nodes, self.num_tree_terms)
        )
        self.tree_bias = nn.Parameter(torch.zeros(self.out_channels, self.num_internal_nodes))

        self.register_buffer(
            "connectivity",
            torch.empty(self.out_channels, self.num_leaves, self.num_inputs_per_leaf, dtype=torch.long),
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.leaf_poly_coeffs, mean=0.0, std=0.05)
        self.leaf_bias.data.zero_()
        nn.init.normal_(self.tree_weights, mean=0.0, std=0.05)
        self.tree_bias.data.zero_()

        patch_features = self.in_channels * self.kernel_size * self.kernel_size
        for oc in range(self.out_channels):
            for leaf in range(self.num_leaves):
                self.connectivity[oc, leaf].copy_(torch.randperm(patch_features)[: self.num_inputs_per_leaf])

    def _apply_activation(self, x: torch.Tensor) -> torch.Tensor:
        if self.activation == "sigmoid":
            return torch.sigmoid(x)
        if self.activation == "relu":
            return torch.relu(x)
        if self.activation == "tanh":
            return torch.tanh(x)
        if self.activation == "hardtanh":
            return torch.nn.functional.hardtanh(x)
        if self.activation == "identity":
            return x
        raise ValueError(f"Unsupported activation: {self.activation}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 4:
            raise ValueError(f"Expected [batch, channels, H, W], got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(f"Expected in_channels={self.in_channels}, got {x.shape[1]}")

        bsz, _, h, w = x.shape
        padded = nn.functional.pad(x, (self.padding, self.padding, self.padding, self.padding))
        out_h = (h + 2 * self.padding - self.kernel_size) // self.stride + 1
        out_w = (w + 2 * self.padding - self.kernel_size) // self.stride + 1

        windows = padded.unfold(2, self.kernel_size, self.stride).unfold(3, self.kernel_size, self.stride)
        windows = windows.permute(0, 2, 3, 1, 4, 5)
        positions = out_h * out_w
        flat_windows = windows.reshape(bsz, positions, self.in_channels * self.kernel_size * self.kernel_size)

        idx = self.connectivity.to(x.device)
        sampled = flat_windows[:, :, idx]
        sampled = sampled.permute(0, 2, 1, 3, 4)

        leaf_monomials = sampled.unsqueeze(dim=-2).pow(
            self.leaf_poly_mask.to(sampled.device, dtype=sampled.dtype)
        ).prod(dim=-1)
        leaf_scores = torch.sum(
            leaf_monomials
            * self.leaf_poly_coeffs.to(sampled.device, dtype=sampled.dtype).view(
                1, self.out_channels, 1, self.num_leaves, self.num_leaf_terms
            ),
            dim=-1,
        ) + self.leaf_bias.to(sampled.device, dtype=sampled.dtype).view(1, self.out_channels, 1, self.num_leaves)
        tree_values = self._apply_activation(leaf_scores)

        offset = 0
        while tree_values.shape[-1] > 1:
            num_groups = tree_values.shape[-1] // self.branch_count
            grouped = tree_values.reshape(bsz, self.out_channels, positions, num_groups, self.branch_count)
            grouped_monomials = grouped.unsqueeze(dim=-2).pow(
                self.tree_poly_mask.to(grouped.device, dtype=grouped.dtype)
            ).prod(dim=-1)
            coeff_block = self.tree_weights[:, offset : offset + num_groups, :].to(grouped.device, dtype=grouped.dtype)
            bias_block = self.tree_bias[:, offset : offset + num_groups].to(grouped.device, dtype=grouped.dtype)
            coeff = coeff_block.unsqueeze(0).unsqueeze(2)
            tree_values = torch.sum(grouped_monomials * coeff, dim=-1) + bias_block.unsqueeze(0).unsqueeze(2)
            offset += num_groups

        out = self._apply_activation(tree_values.squeeze(-1)).reshape(bsz, self.out_channels, out_h, out_w)
        return out


class ConvPolyLUTExpNet(nn.Module):
    """CIFAR-10 network with tree-style polynomial conv blocks."""

    def __init__(
        self,
        num_classes: int = 10,
        base_channels: int = 24,
        input_percent: float = 0.2,
        branch_count: int = 4,
        conv_depth: int = 1,
        max_selected_features: int = 8,
        activation: str = "hardtanh",
        hidden_dim: Optional[int] = None,
    ) -> None:
        super().__init__()
        self.conv1 = TreePolyConv2d(
            in_channels=3,
            out_channels=base_channels,
            kernel_size=4,
            stride=1,
            padding=0,
            input_percent=input_percent,
            branch_count=branch_count,
            depth=conv_depth,
            max_selected_features=max_selected_features,
            activation=activation,
        )
        self.conv2 = TreePolyConv2d(
            in_channels=base_channels,
            out_channels=base_channels * 2,
            kernel_size=3,
            stride=2,
            padding=0,
            input_percent=input_percent,
            branch_count=branch_count,
            depth=conv_depth,
            max_selected_features=max_selected_features,
            activation=activation,
        )
        self.conv3 = TreePolyConv2d(
            in_channels=base_channels * 2,
            out_channels=base_channels * 4,
            kernel_size=3,
            stride=2,
            padding=0,
            input_percent=input_percent,
            branch_count=branch_count,
            depth=conv_depth,
            max_selected_features=max_selected_features,
            activation=activation,
        )

        final_spatial = self._final_spatial_size(32)
        flatten_dim = (base_channels * 4) * final_spatial * final_spatial
        poly_hidden = max(64, flatten_dim // 4) if hidden_dim is None else int(hidden_dim)

        self.poly_fc = ExponentialPolyLayer(
            in_features=flatten_dim,
            out_features=poly_hidden,
            input_percent=input_percent,
            max_selected_features=max_selected_features,
            activation=activation,
        )
        self.classifier = nn.Linear(poly_hidden, num_classes)

    @staticmethod
    def _final_spatial_size(size: int) -> int:
        size = (size - 4) // 1 + 1
        size = (size - 3) // 2 + 1
        size = (size - 3) // 2 + 1
        return size

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.reshape(x.shape[0], -1)
        x = self.poly_fc(x)
        return self.classifier(x)
