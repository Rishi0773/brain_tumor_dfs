import numpy as np

def perform_dfs(img, seed_point, threshold):
    rows, cols = img.shape
    visited = np.zeros((rows, cols), dtype=bool)
    segmented_pixels = []
    stack = [seed_point]

    while stack:
        x, y = stack.pop()

        if x < 0 or x >= rows or y < 0 or y >= cols:
            continue
        if visited[x, y] or img[x, y] < threshold:
            continue

        visited[x, y] = True
        segmented_pixels.append((x, y))

        # Check 4-way neighbors (Up, Down, Left, Right)
        for dx, dy in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            stack.append((x + dx, y + dy))

    return segmented_pixels, visited