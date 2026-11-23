
import numpy as np


def project(candidate, original, epsilon):
    """Keep every pixel within the permitted perturbation range."""
    base = original.astype(np.float32)

    lower = np.maximum(0, base - epsilon)
    upper = np.minimum(255, base + epsilon)

    return np.clip(candidate, lower, upper).round().astype(np.uint8)


def expand_grid(grid, height, width):
    """Expand a low-resolution grid to image dimensions."""
    y = np.minimum(
        np.arange(height) * grid.shape[0] // height,
        grid.shape[0] - 1
    )

    x = np.minimum(
        np.arange(width) * grid.shape[1] // width,
        grid.shape[1] - 1
    )

    return grid[y[:, None], x[None, :]]


def optimize(
    original,
    score,
    method,
    epsilon,
    iterations,
    seed,
    grid_size=32
):
    """
    Black-box optimization for controlled model robustness testing.

    Tracks score improvements and evaluates the original image,
    candidate images, and final result consistently.
    """

    original = np.asarray(original, dtype=np.uint8)

    if original.ndim != 3 or original.shape[2] != 3:
        raise ValueError("Expected an RGB image with 3 channels.")

    if epsilon < 0:
        raise ValueError("epsilon cannot be negative.")

    if iterations < 1:
        raise ValueError("iterations must be at least 1.")

    if grid_size < 1:
        raise ValueError("grid_size must be at least 1.")

    rng = np.random.default_rng(seed)

    height, width = original.shape[:2]

    shape = (
        min(grid_size, height),
        min(grid_size, width),
        3
    )

    base = original.astype(np.float32)

    best = original.copy()
    best_score = float(score(best))
    queries = 1

    print("Initial score:", best_score)

    if epsilon == 0:
        return best, queries

    latent = np.zeros(shape, dtype=np.float32)

    sigma = max(1.0, epsilon / 4.0)
    step = max(0.5, epsilon / 12.0)

    for iteration in range(iterations):

        if method not in (
            "NESAttack",
            "SPSAAttack",
            "FourierSearchAttack"
        ):
            raise ValueError(
                f"Unknown optimization method: {method}"
            )

        if method == "FourierSearchAttack":

            yy, xx = np.mgrid[0:height, 0:width]

            fx, fy = rng.integers(0, 9, size=2)

            phase = rng.uniform(0, 2 * np.pi)

            wave = np.cos(
                2 * np.pi * (
                    fx * xx / width +
                    fy * yy / height
                ) + phase
            )

            direction = wave[..., None] * rng.choice(
                [-1.0, 1.0],
                size=3
            )

            candidate = project(
                best.astype(np.float32) + step * direction,
                original,
                epsilon
            )

            value = float(score(candidate))
            queries += 1

            if value < best_score:
                best = candidate.copy()
                best_score = value

        else:

            if method == "SPSAAttack":
                direction = rng.choice(
                    [-1.0, 1.0],
                    size=shape
                )
            else:
                direction = rng.normal(
                    size=shape
                )

                direction /= (
                    np.linalg.norm(direction) + 1e-8
                )

            direction = direction.astype(np.float32)

            positive_grid = np.clip(
                latent + sigma * direction,
                -epsilon,
                epsilon
            )

            negative_grid = np.clip(
                latent - sigma * direction,
                -epsilon,
                epsilon
            )

            plus = project(
                base + expand_grid(
                    positive_grid,
                    height,
                    width
                ),
                original,
                epsilon
            )

            minus = project(
                base + expand_grid(
                    negative_grid,
                    height,
                    width
                ),
                original,
                epsilon
            )

            positive = float(score(plus))
            negative = float(score(minus))

            queries += 2

            if positive < best_score:
                best = plus.copy()
                best_score = positive

            if negative < best_score:
                best = minus.copy()
                best_score = negative

            gradient_estimate = (
                (positive - negative) /
                (2.0 * sigma)
            ) * direction

            latent = np.clip(
                latent - step * np.sign(gradient_estimate),
                -epsilon,
                epsilon
            )

            candidate = project(
                base + expand_grid(
                    latent,
                    height,
                    width
                ),
                original,
                epsilon
            )

            value = float(score(candidate))
            queries += 1

            if value < best_score:
                best = candidate.copy()
                best_score = value

        if (iteration + 1) % 10 == 0:
            print(
                f"{method}: {iteration + 1}/{iterations} "
                f"| Best score: {best_score:.6f} "
                f"| Queries: {queries}",
                flush=True
            )

    print("\nOptimization completed.")
    print("Best score:", best_score)
    print("Total queries:", queries)

    return best, queries
