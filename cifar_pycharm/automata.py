import numpy as np
import matplotlib
# Set backend before importing pyplot
matplotlib.use('TkAgg')  # Use Tkinter backend
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# Define grid size
GRID_SIZE = 20
TIME_STEPS = 50  # Number of iterations

# Define cell states
EMPTY = 0
HEAD = 1  # Head of the replicating structure
TAIL = 2  # Tail of the replicating structure
COPY = 3  # Cells involved in replication

# Initialize grid with an initial replicating pattern
grid = np.zeros((GRID_SIZE, GRID_SIZE), dtype=int)

# Define a simple self-replicating loop pattern
pattern = [
    [HEAD, TAIL, EMPTY],
    [COPY, COPY, HEAD],
    [EMPTY, TAIL, COPY]
]

# Place the pattern in the middle of the grid
start_x, start_y = GRID_SIZE // 2, GRID_SIZE // 2
for i in range(len(pattern)):
    for j in range(len(pattern[0])):
        grid[start_x + i, start_y + j] = pattern[i][j]

# Function to apply the rules for replication
def update(frame):
    global grid
    new_grid = np.copy(grid)
    for x in range(1, GRID_SIZE - 1):
        for y in range(1, GRID_SIZE - 1):
            if grid[x, y] == HEAD:
                new_grid[x, y] = TAIL  # Head becomes tail
            elif grid[x, y] == TAIL:
                new_grid[x, y] = COPY  # Tail converts to copy
            elif grid[x, y] == COPY:
                # Check empty space to replicate structure
                if grid[x + 1, y] == EMPTY:
                    new_grid[x + 1, y] = HEAD
                if grid[x, y + 1] == EMPTY:
                    new_grid[x, y + 1] = HEAD
                if grid[x, y - 1] == EMPTY:
                    new_grid[x, y - 1] = HEAD
                if grid[x, y - 1] == EMPTY:
                    new_grid[x, y - 1] = HEAD
    grid = new_grid
    im.set_array(grid)
    return [im]

# Visualization setup
fig, ax = plt.subplots()
cmap = matplotlib.colormaps["viridis"].resampled(4)
im = ax.imshow(grid, cmap=cmap, vmin=0, vmax=3)
ax.set_title("Self-Replication")
ax.set_xticks([])
ax.set_yticks([])

# Create animation
ani = animation.FuncAnimation(
    fig,
    update,
    frames=TIME_STEPS,
    blit=True,
    repeat=False
)

plt.show()