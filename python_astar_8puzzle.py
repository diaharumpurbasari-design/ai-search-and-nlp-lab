from heapq import heappush, heappop

# Fungsi heuristik: jumlah jarak Manhattan untuk keseluruhan ubin
def heuristic(state, goal):
    distance = 0
    for num in range(1, 9):
        x1, y1 = [(ix, iy) for ix, row in enumerate(state) for iy, i in enumerate(row) if i == num][0]
        x2, y2 = [(ix, iy) for ix, row in enumerate(goal) for iy, i in enumerate(row) if i == num][0]
        distance += abs(x1 - x2) + abs(y1 - y2)
    return distance

# Fungsi untuk menghasilkan state tetangga
def neighbors(state):
    def swap(r1, c1, r2, c2):
        new_state = [list(row) for row in state]
        new_state[r1][c1], new_state[r2][c2] = new_state[r2][c2], new_state[r1][c1]
        return tuple(tuple(row) for row in new_state)

    neighbors = []
    r, c = [(ix, iy) for ix, row in enumerate(state) for iy, i in enumerate(row) if i == 0][0]

    for dr, dc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
        nr, nc = r + dr, c + dc
        if 0 <= nr < 3 and 0 <= nc < 3:
            neighbors.append(swap(r, c, nr, nc))
    return neighbors

def a_star(start, goal):
    start = tuple(tuple(row) for row in start)
    goal = tuple(tuple(row) for row in goal)
    open_set = []
    heappush(open_set, (heuristic(start, goal), 0, start, []))

    visited = set()
    while open_set:
        est_total, cost, current, path = heappop(open_set)

        if current == goal:
            return path + [current]

        if current in visited:
            continue

        visited.add(current)

        for neighbor in neighbors(current):
            if neighbor not in visited:
                heappush(open_set, (cost + 1 + heuristic(neighbor, goal), cost + 1, neighbor, path + [current]))

    return None

start_state = [
    [2, 8, 3],
    [1, 6, 4],
    [7, 0, 5]
]

goal_state = [
    [1, 2, 3],
    [8, 0, 4],
    [7, 6, 5]
]

solution_path = a_star(start_state, goal_state)
if solution_path:
    print(f"Jumlah langkah solusi: {len(solution_path) - 1}")
    for step in solution_path:
        for row in step:
            print(row)
        print()
else:
    print("Tidak ditemukan solusi.")