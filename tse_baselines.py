# Copyright (c) 2024
# Adapted baseline policies for TSE MRI data

"""
TSE Baseline Policies
=====================
Baseline acquisition policies for TSE (Turbo Spin Echo) MRI data.

Includes:
    - RandomPolicy: Uniform random k-space line selection
    - RandomLowBiasPolicy: Gaussian-biased center sampling (Cartesian)
    - LowestIndexPolicy: Sequential low-to-high frequency acquisition
    - OneStepGreedyOracle: Myopic best-line selection
    - CenterOutPolicy: Center-out k-space sampling (Cartesian)
    - GoldenAnglePolicy: Golden angle spoke selection (radial)
    - SequentialPolicy: Sequential spoke selection (radial)
    - EquispacedPolicy: Equispaced undersampling pattern
"""

import abc
from typing import Any, Dict, List, Optional

import numpy as np
import torch


class Policy:
    """Base class for all k-space acquisition policies."""

    def __init__(self, *args, **kwargs):
        pass

    @abc.abstractmethod
    def get_action(self, obs: Dict[str, Any], **kwargs: Any) -> List[int]:
        """Returns a list of actions for a batch of observations."""
        pass

    def __call__(self, obs: Dict[str, Any], **kwargs: Any) -> List[int]:
        return self.get_action(obs, **kwargs)

    def reset(self):
        """Reset policy state for a new episode (optional)."""
        pass


class RandomPolicy(Policy):
    """
    Random k-space line selection policy.

    Selects one of the available (unsampled) k-space lines uniformly at random.

    Args:
        seed: Random seed for reproducibility
    """

    def __init__(self, seed: Optional[int] = None):
        super().__init__()
        self.rng = torch.Generator()
        if seed is not None:
            self.rng.manual_seed(seed)

    def get_action(self, obs: Dict[str, Any], **_kwargs) -> List[int]:
        """
        Returns random actions without replacement.

        Args:
            obs: Dictionary containing 'mask' tensor of shape (batch, kspace_width)

        Returns:
            List of k-space column indices, one per batch element
        """
        mask = obs["mask"]
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask)

        # Handle 1D mask
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)

        # Sample from unmasked (available) columns
        actions = (
            (mask.logical_not().float() + 1e-6)
            .multinomial(1, generator=self.rng)
            .squeeze(-1)
            .tolist()
        )

        if isinstance(actions, int):
            actions = [actions]

        return actions


class RandomLowBiasPolicy(Policy):
    """
    Random k-space selection with bias towards low frequencies (center).

    Uses a Gaussian distribution centered at the k-space center,
    combined with a uniform distribution for exploration.

    Args:
        acceleration: Controls the ratio of Gaussian to uniform sampling
        centered: If True, assumes low frequencies are in the center
        seed: Random seed for reproducibility
    """

    def __init__(
        self,
        acceleration: float = 4.0,
        centered: bool = True,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.acceleration = acceleration
        self.centered = centered
        self.rng = np.random.RandomState(seed)

    def get_action(self, obs: Dict[str, Any], **_kwargs) -> List[int]:
        mask = obs["mask"]
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        if mask.ndim == 1:
            mask = mask.reshape(1, -1)

        new_mask = self._cartesian_mask(mask)
        action = (new_mask - mask).argmax(axis=1)
        return action.tolist()

    @staticmethod
    def _normal_pdf(length: int, sensitivity: float) -> np.ndarray:
        """Compute Gaussian PDF centered at the middle."""
        return np.exp(-sensitivity * (np.arange(length) - length / 2) ** 2)

    def _cartesian_mask(self, current_mask: np.ndarray) -> np.ndarray:
        batch_size, image_width = current_mask.shape

        # Gaussian centered at k-space center
        pdf_x = self._normal_pdf(image_width, 0.5 / (image_width / 10.0) ** 2)
        pdf_x = np.expand_dims(pdf_x, axis=0)

        # Add uniform component
        lmda = image_width / (2.0 * self.acceleration)
        pdf_x += lmda * 1.0 / image_width

        # Handle centered vs non-centered k-space
        new_mask = (
            np.fft.ifftshift(current_mask, axes=1)
            if not self.centered
            else current_mask.copy()
        )

        # Zero out already sampled columns
        pdf_x = pdf_x * np.logical_not(new_mask)

        # Normalize and sample
        pdf_x /= pdf_x.sum(axis=1, keepdims=True) + 1e-10

        indices = [
            self.rng.choice(image_width, 1, False, pdf_x[i]).item()
            for i in range(batch_size)
        ]
        new_mask[range(batch_size), indices] = 1

        if not self.centered:
            new_mask = np.fft.ifftshift(new_mask, axes=1)

        return new_mask


class LowestIndexPolicy(Policy):
    """
    Sequential low-to-high frequency k-space selection.

    Selects k-space lines starting from low frequencies and progressing
    to high frequencies. Can alternate between sides of k-space.

    Args:
        alternate_sides: If True, alternates between left and right sides
        centered: If True, assumes low frequencies are in the center
    """

    def __init__(self, alternate_sides: bool = True, centered: bool = True):
        super().__init__()
        self.alternate_sides = alternate_sides
        self.centered = centered
        self.bottom_side = True

    def reset(self):
        self.bottom_side = True

    def get_action(self, obs: Dict[str, Any], **_kwargs) -> List[int]:
        mask = obs["mask"]
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        if mask.ndim == 1:
            mask = mask.reshape(1, -1)

        new_mask = self._get_new_mask(mask)
        action = (new_mask - mask).argmax(axis=1)
        return action.tolist()

    def _get_new_mask(self, current_mask: np.ndarray) -> np.ndarray:
        # Convert to non-centered for consistent processing
        new_mask = (
            np.fft.ifftshift(current_mask, axes=1)
            if self.centered
            else current_mask.copy()
        )

        if self.bottom_side:
            idx = np.arange(new_mask.shape[1], 0, -1)
        else:
            idx = np.arange(new_mask.shape[1])

        if self.alternate_sides:
            self.bottom_side = not self.bottom_side

        # Find first unsampled position
        indices = (np.logical_not(new_mask) * idx).argmax(axis=1)
        indices = np.expand_dims(indices, axis=1)
        new_mask[range(new_mask.shape[0]), indices.squeeze()] = 1

        if self.centered:
            new_mask = np.fft.ifftshift(new_mask, axes=1)

        return new_mask


class OneStepGreedyOracle(Policy):
    """
    One-step greedy oracle policy.

    Evaluates multiple candidate actions and selects the one that
    produces the best reconstruction quality.

    Args:
        env: The TSE environment
        metric: Score metric to optimize ('mse', 'nmse', 'ssim', 'psnr')
        num_samples: Number of random actions to evaluate (None = all)
        rng: Random number generator
    """

    def __init__(
        self,
        env,  # TSEEnv
        metric: str = 'ssim',
        num_samples: Optional[int] = 10,
        rng: Optional[np.random.RandomState] = None,
    ):
        super().__init__()
        self.env = env
        self.metric = metric
        self.num_samples = num_samples
        self.rng = rng if rng is not None else np.random.RandomState()

    def get_action(self, obs: Dict[str, Any], **_kwargs) -> List[int]:
        """
        Returns the action that maximizes reconstruction quality.

        Evaluates candidate actions using env.try_action() and
        selects the best one according to the specified metric.
        """
        mask = obs["mask"]
        if isinstance(mask, np.ndarray):
            mask = torch.from_numpy(mask)
        if mask.ndim == 1:
            mask = mask.unsqueeze(0)

        batch_size = mask.shape[0]

        # Get available actions for each batch element
        all_action_lists = []
        for i in range(batch_size):
            available = mask[i].logical_not().nonzero().squeeze(-1).tolist()

            if isinstance(available, int):
                available = [available]

            self.rng.shuffle(available)

            # Pad if needed
            if self.num_samples and len(available) < self.num_samples:
                available.extend([0] * (self.num_samples - len(available)))

            all_action_lists.append(available)

        # Evaluate actions
        num_to_try = self.num_samples if self.num_samples else len(all_action_lists[0])
        all_scores = np.zeros((batch_size, num_to_try))

        for i in range(num_to_try):
            batch_action = [action_list[i] for action_list in all_action_lists]
            _, new_score = self.env.try_action(batch_action)
            all_scores[:, i] = new_score[self.metric]

        # For error metrics, we want to minimize
        if self.metric in ["mse", "nmse"]:
            all_scores *= -1

        # Select best action for each batch element
        best_indices = all_scores.argmax(axis=1)
        return [all_action_lists[i][best_indices[i]] for i in range(batch_size)]


class CenterOutPolicy(Policy):
    """
    Center-out k-space sampling policy.

    Starts from the center of k-space and moves outward,
    which is a common MRI acquisition strategy.

    Args:
        centered: If True, assumes low frequencies are in the center
    """

    def __init__(self, centered: bool = True):
        super().__init__()
        self.centered = centered
        self._step = 0

    def reset(self):
        """Reset the step counter for a new episode."""
        self._step = 0

    def get_action(self, obs: Dict[str, Any], **_kwargs) -> List[int]:
        mask = obs["mask"]
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        if mask.ndim == 1:
            mask = mask.reshape(1, -1)

        batch_size, width = mask.shape
        center = width // 2

        # Alternate between positive and negative offsets from center
        if self._step % 2 == 0:
            offset = self._step // 2
        else:
            offset = -(self._step // 2 + 1)

        action_idx = center + offset

        # Clamp to valid range
        action_idx = max(0, min(width - 1, action_idx))

        # If already sampled, find nearest unsampled
        actions = []
        for i in range(batch_size):
            idx = action_idx
            if mask[i, idx] == 1:
                # Find nearest unsampled column
                for delta in range(1, width):
                    if idx + delta < width and mask[i, idx + delta] == 0:
                        idx = idx + delta
                        break
                    if idx - delta >= 0 and mask[i, idx - delta] == 0:
                        idx = idx - delta
                        break
            actions.append(idx)

        self._step += 1
        return actions


class GoldenAnglePolicy(Policy):
    """
    Golden angle radial spoke selection policy.

    Selects spokes at golden angle increments (~111.246°), which provides
    near-uniform angular coverage at any truncation point. This is the
    standard baseline for radial MRI (used in GRASP, XD-GRASP, etc.).

    The sequence starts from the last initial spoke's angular position so
    that new spokes complement what is already sampled, rather than
    ignoring the initial coverage.

    Args:
        seed: Random seed for tie-breaking when multiple initial spokes exist
    """

    GOLDEN_ANGLE_DEG = 180.0 * (3.0 - 5.0 ** 0.5)  # ~111.246°

    def __init__(self, seed: Optional[int] = None):
        super().__init__()
        self.rng = np.random.RandomState(seed)
        self._initialized = False
        self._sample_order = None
        self._current_idx = 0

    def reset(self):
        """Reset for a new episode."""
        self._initialized = False
        self._current_idx = 0

    def _initialize_order(self, num_spokes: int, mask: np.ndarray):
        """Pre-compute the golden angle spoke order starting from initial spokes."""
        angle_per_spoke = 180.0 / num_spokes

        # Find already-sampled spokes and start from the last one's angle
        initial_spokes = np.where(mask[0] == 1)[0]
        if len(initial_spokes) > 0:
            # Use the highest-index initial spoke's angle as the starting point
            last_initial = initial_spokes[-1]
            start_angle = (last_initial * angle_per_spoke + self.GOLDEN_ANGLE_DEG) % 180.0
        else:
            # No initial spokes — random start
            start_angle = self.rng.uniform(0, 180.0)

        # Generate spoke indices via golden angle increments
        initial_set = set(initial_spokes.tolist())
        spoke_indices = []
        seen = set(initial_set)  # treat initial spokes as already visited
        angle = start_angle
        # Generate enough candidates to cover all spokes
        for _ in range(num_spokes * 2):
            idx = int(angle / angle_per_spoke) % num_spokes
            if idx not in seen:
                seen.add(idx)
                spoke_indices.append(idx)
            angle = (angle + self.GOLDEN_ANGLE_DEG) % 180.0
            if len(seen) == num_spokes:
                break

        self._sample_order = spoke_indices
        self._initialized = True

    def get_action(self, obs: Dict[str, Any], **_kwargs) -> List[int]:
        mask = obs["mask"]
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        if mask.ndim == 1:
            mask = mask.reshape(1, -1)

        batch_size, num_spokes = mask.shape

        if not self._initialized:
            self._initialize_order(num_spokes, mask)

        # Get next unsampled spoke from golden angle order
        action = None
        while self._current_idx < len(self._sample_order):
            candidate = self._sample_order[self._current_idx]
            self._current_idx += 1
            if mask[0, candidate] == 0:
                action = candidate
                break

        # Fall back to random if order exhausted
        if action is None:
            available = np.where(mask[0] == 0)[0]
            action = self.rng.choice(available) if len(available) > 0 else 0

        return [action] * batch_size


class SequentialPolicy(Policy):
    """
    Sequential spoke selection policy.

    Picks spokes in order (0, 1, 2, ...), skipping already-sampled ones.
    This clusters all acquired spokes in a narrow angular range, giving
    worst-case angular coverage. Useful as a lower-bound baseline to
    demonstrate that spoke ordering matters.
    """

    def __init__(self):
        super().__init__()

    def get_action(self, obs: Dict[str, Any], **_kwargs) -> List[int]:
        mask = obs["mask"]
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        if mask.ndim == 1:
            mask = mask.reshape(1, -1)

        batch_size, width = mask.shape

        # Pick the lowest-index unsampled spoke
        actions = []
        for i in range(batch_size):
            available = np.where(mask[i] == 0)[0]
            actions.append(int(available[0]) if len(available) > 0 else 0)

        return actions


class EquispacedPolicy(Policy):
    """
    Equispaced k-space sampling policy.

    Samples k-space lines at regular intervals, which is commonly
    used in accelerated MRI. Assumes the environment has already
    sampled initial center lines.

    The step size is computed dynamically based on the budget and width
    to ensure lines are evenly distributed across the entire k-space.

    Args:
        budget: Number of lines to acquire (determines step size)
        seed: Random seed for offset randomization
    """

    def __init__(
        self,
        budget: int = 18,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.budget = budget
        self.rng = np.random.RandomState(seed)
        self._initialized = False
        self._sample_order = None
        self._current_idx = 0

    def reset(self):
        """Reset for a new episode."""
        self._initialized = False
        self._current_idx = 0

    def _initialize_order(self, width: int, mask: np.ndarray):
        """Pre-compute the equispaced sampling order based on budget."""
        # Compute step size to evenly distribute budget lines across width
        # step = width / budget, e.g., 200 / 18 ≈ 11
        step = width / self.budget

        # Generate equispaced line indices
        # Use floating point to maintain even spacing, then round to int
        equispaced_lines = [int(round(i * step)) for i in range(self.budget)]

        # Ensure indices are within bounds
        equispaced_lines = [min(i, width - 1) for i in equispaced_lines]

        # Remove duplicates while preserving order
        seen = set()
        unique_lines = []
        for line in equispaced_lines:
            if line not in seen:
                seen.add(line)
                unique_lines.append(line)

        # Filter out already-sampled lines (from initial center sampling by env)
        self._sample_order = [i for i in unique_lines if mask[0, i] == 0]
        self._initialized = True

    def get_action(self, obs: Dict[str, Any], **_kwargs) -> List[int]:
        mask = obs["mask"]
        if isinstance(mask, torch.Tensor):
            mask = mask.cpu().numpy()
        if mask.ndim == 1:
            mask = mask.reshape(1, -1)

        batch_size, width = mask.shape

        if not self._initialized:
            self._initialize_order(width, mask)

        # Get next unsampled action from pre-computed order
        action = None
        while self._current_idx < len(self._sample_order):
            candidate = self._sample_order[self._current_idx]
            self._current_idx += 1
            # Skip if already sampled (could happen if same line selected twice)
            if mask[0, candidate] == 0:
                action = candidate
                break

        # Fall back to random if equispaced order exhausted
        if action is None:
            available = np.where(mask[0] == 0)[0]
            action = self.rng.choice(available) if len(available) > 0 else 0

        return [action] * batch_size


# Dictionary mapping policy names to classes for easy instantiation
POLICY_REGISTRY = {
    'random': RandomPolicy,
    'random_low_bias': RandomLowBiasPolicy,
    'lowest_index': LowestIndexPolicy,
    'one_step_greedy': OneStepGreedyOracle,
    'center_out': CenterOutPolicy,
    'golden_angle': GoldenAnglePolicy,
    'sequential': SequentialPolicy,
    'equispaced': EquispacedPolicy,
}


def get_policy(name: str, **kwargs) -> Policy:
    """
    Factory function to create policies by name.

    Args:
        name: Policy name (see POLICY_REGISTRY)
        **kwargs: Arguments passed to policy constructor

    Returns:
        Instantiated policy
    """
    if name not in POLICY_REGISTRY:
        raise ValueError(f"Unknown policy: {name}. Available: {list(POLICY_REGISTRY.keys())}")

    return POLICY_REGISTRY[name](**kwargs)


# Test
if __name__ == "__main__":
    print("Testing TSE baseline policies...")

    # Create dummy observation
    batch_size = 2
    kspace_width = 368

    # Start with some columns already acquired
    mask = torch.zeros(batch_size, kspace_width)
    mask[:, 180:188] = 1  # Center 8 columns acquired

    obs = {"mask": mask}

    # Test each policy
    policies = [
        ("Random", RandomPolicy(seed=42)),
        ("Random Low Bias", RandomLowBiasPolicy(acceleration=4.0, seed=42)),
        ("Lowest Index", LowestIndexPolicy(alternate_sides=True)),
        ("Center Out", CenterOutPolicy()),
        ("Equispaced", EquispacedPolicy(budget=18, seed=42)),
    ]

    for name, policy in policies:
        policy.reset()
        action = policy.get_action(obs)
        print(f"{name}: actions = {action}")
