import heapq

# --- 1. Definisi Goal State & Board Utilities ---

# Goal state: tuple 3x3 (row-major order)
# 1 2 3
# 4 5 6
# 7 8 0 (0 adalah kotak kosong)
GOAL_STATE = (1, 2, 3, 4, 5, 6, 7, 8, 0)

# Goal positions (posisi target (row, col) untuk setiap tile)
GOAL_POSITIONS = {
    0: (2, 2), 1: (0, 0), 2: (0, 1), 3: (0, 2),
    4: (1, 0), 5: (1, 1), 6: (1, 2), 7: (2, 0), 8: (2, 1)
}

def get_empty_tile_index(board):
    """Mencari indeks (0-8) dari kotak kosong (0)."""
    return board.index(0)

def get_manhattan_distance(board):
    """
    Menghitung heuristik Manhattan Distance (h(n)).
    Jarak total setiap tile dari posisinya saat ini ke posisi target.
    """
    h_cost = 0
    for i in range(9):
        tile = board[i]
        if tile == 0:
            continue
        
        # Posisi saat ini (row, col)
        current_row, current_col = divmod(i, 3)
        
        # Posisi target (row, col)
        target_row, target_col = GOAL_POSITIONS[tile]
        
        # Hitung jarak Manhattan
        h_cost += abs(current_row - target_row) + abs(current_col - target_col)
    
    return h_cost

# --- 2. State Class (Node) ---

class PuzzleState:
    """Mewakili satu keadaan (node) dalam ruang pencarian."""
    def __init__(self, board, parent=None, action=None, cost_g=0):
        self.board = board       # Tuple: keadaan papan saat ini
        self.parent = parent     # State sebelumnya (untuk rekonstruksi jalur)
        self.action = action     # Aksi untuk mencapai state ini ('Up', 'Down', etc.)
        self.cost_g = cost_g     # Biaya dari start state (g(n))
        self.cost_h = get_manhattan_distance(board) # Heuristik (h(n))
        self.cost_f = self.cost_g + self.cost_h # Total biaya (f(n))

    def __lt__(self, other):
        """Operator 'less than' untuk Priority Queue (heapq)."""
        return self.cost_f < other.cost_f

    def __hash__(self):
        """Membuat state hashable (untuk set/dict) berdasarkan board."""
        return hash(self.board)

    def __eq__(self, other):
        """Membandingkan kesamaan state (untuk set/dict) berdasarkan board."""
        return self.board == other.board

    def get_neighbors(self):
        """Menghasilkan semua state tetangga yang valid (suksesor)."""
        idx = get_empty_tile_index(self.board)
        row, col = divmod(idx, 3)
        neighbors = []

        # (dr, dc, action, swap_idx) -> (row change, col change, action name, new index for 0)
        moves = {
            (0, 1): ('Right', idx + 1),  # Kolom ke kanan
            (0, -1): ('Left', idx - 1),  # Kolom ke kiri
            (1, 0): ('Down', idx + 3),   # Baris ke bawah
            (-1, 0): ('Up', idx - 3),    # Baris ke atas
        }

        for (dr, dc), (action, new_idx) in moves.items():
            new_row, new_col = row + dr, col + dc
            
            # Cek apakah gerakan valid (masih di dalam batas 3x3)
            if 0 <= new_row < 3 and 0 <= new_col < 3:
                
                # Buat papan baru dengan menukar 0 dan tile di new_idx
                new_board_list = list(self.board)
                new_board_list[idx], new_board_list[new_idx] = new_board_list[new_idx], new_board_list[idx]
                new_board = tuple(new_board_list)
                
                # Buat state baru
                neighbors.append(
                    PuzzleState(new_board, self, action, self.cost_g + 1)
                )
        return neighbors

# --- 3. Implementasi Algoritma A* ---

def solve_8_puzzle_astar(initial_board):
    """
    Penerapan algoritma A* untuk menyelesaikan 8-Puzzle.
    """
    
    # Inisialisasi start state
    start_state = PuzzleState(initial_board)
    
    # Priority Queue (OPEN List) untuk menyimpan node yang akan dieksplorasi
    # Menyimpan (f_cost, state) untuk menggunakan heapq
    open_list = [(start_state.cost_f, start_state)]
    
    # Set (CLOSED List) untuk melacak state yang sudah dikunjungi/dievaluasi
    # Menyimpan board tuple agar pengecekan cepat O(1)
    closed_list = {initial_board}

    # Dictionary untuk melacak biaya g(n) terendah yang pernah ditemukan untuk setiap state
    # Digunakan untuk 're-queuing' jika ditemukan jalur yang lebih pendek
    g_costs = {initial_board: 0}

    # Main A* loop
    while open_list:
        # Ambil state dengan f(n) terendah dari priority queue
        f_cost, current_state = heapq.heappop(open_list)
        
        # Cek apakah sudah mencapai goal
        if current_state.board == GOAL_STATE:
            return reconstruct_path(current_state)

        # Hasilkan tetangga (suksesor)
        for neighbor in current_state.get_neighbors():
            
            # Jika state tetangga sudah pernah dikunjungi dan biaya g(n) nya tidak lebih baik, lewati
            if neighbor.board in g_costs and neighbor.cost_g >= g_costs[neighbor.board]:
                 continue

            # Jika belum pernah dikunjungi ATAU ditemukan jalur yang lebih pendek
            g_costs[neighbor.board] = neighbor.cost_g
            
            # Tambahkan ke OPEN List
            heapq.heappush(open_list, (neighbor.cost_f, neighbor))
            
            # Tandai sebagai dikunjungi (biaya sudah di-update)
            closed_list.add(neighbor.board)

    return None # Solusi tidak ditemukan (hanya terjadi jika puzzle tidak solvable)

def reconstruct_path(goal_state):
    """Membangun kembali jalur dari goal state kembali ke start state."""
    path = []
    current = goal_state
    while current:
        path.append(current)
        current = current.parent
    
    # Path dari start ke goal (reverse order)
    return path[::-1] 

# --- 4. Contoh Penggunaan ---

# Initial State
# Contoh 1: Gampang
# START_BOARD = (1, 2, 3, 4, 5, 6, 0, 7, 8) 
# Contoh 2: Agak sulit (dari Jurnal: 4, 1, 3, 7, 2, 5, 8, 0, 6)
START_BOARD = (4, 1, 3, 7, 2, 5, 8, 0, 6)

def print_board(board):
    for i in range(0, 9, 3):
        print(board[i:i+3])

print("--- 8-Puzzle Solver dengan Algoritma A* ---")
print("\nInitial State:")
print_board(START_BOARD)
print(f"Heuristik h(n) awal: {get_manhattan_distance(START_BOARD)}")

if START_BOARD == GOAL_STATE:
    print("\nState awal adalah goal state. Selesai.")
else:
    solution_path = solve_8_puzzle_astar(START_BOARD)

    if solution_path:
        print(f"\nSolusi ditemukan dalam {len(solution_path) - 1} langkah:")
        
        for i, state in enumerate(solution_path):
            print(f"\nLangkah {i}: Aksi '{state.action or 'START'}'")
            print(f"g(n)={state.cost_g}, h(n)={state.cost_h}, f(n)={state.cost_f}")
            print_board(state.board)
            if i == len(solution_path) - 1:
                print("GOAL TERCAPAI!")
    else:
        print("\nSolusi tidak ditemukan (Mungkin state tidak solvable).")