"""Tic Tac Toe and Ultimate Tic Tac Toe game using Pygame.

This module implements a small game application with two main modes:

1. Classic Tic Tac Toe:
   - Supports 3x3, 4x4 and 5x5 boards.
   - Win condition scales with board size (e.g. 4 in a row on 5x5).

2. Ultimate Tic Tac Toe:
   - 3x3 grid of 3x3 mini-boards.
   - The next move is constrained by the previous player's small-cell choice.
   - A player wins the whole game by winning 3 mini-boards in a row.

On the right side we show:
- Scores for O and X across games.
- The current mode and some short rules.
- Simple buttons (restart, reset scores, back to menu).

The main loop is event driven:
- "menu" screen: choose the game variant.
- "game" screen: actually play the selected variant.
"""

# MODULES
import pygame as pg
import sys
import numpy as np
import random  # for random starting player

# Initialise Pygame once at the top of the module so everything is ready
pg.init()

# ---------------------------------------------------------------------------
# Global layout and style configuration
# ---------------------------------------------------------------------------

# Overall size of the game board area on the left (panel is on the right)
WIDTH = 600
HEIGHT = WIDTH  # we keep the board area perfectly square

# Margins around the board and inside the panel containers
OUTER_MARGIN = 20        # margin between window border and outer board/panel box
INNER_MARGIN = 20        # margin between outer box and inner content (grid/panel)

BOARD_BOX_RADIUS = 20    # corner radius for the board container (rounded corners)
PANEL_BOX_RADIUS = 20    # corner radius for the info panel

LINE_WIDTH = 6           # default grid line width (updated later for some board sizes)

# Panel width: roughly two columns worth of the 3x3 board (visually balanced)
PANEL_WIDTH = 2 * (WIDTH // 3)
# Full window width = board area + side panel
WINDOW_WIDTH = WIDTH + PANEL_WIDTH

# Default win condition for classic mode (updated for 5x5)
WIN_CONDITION = 3

# Classic board configuration (this is changed when switching sizes)
BOARD_ROWS = 3
BOARD_COLS = 3

# Geometry derived from board size (updated whenever the board size changes)
SQUARE_SIZE = WIDTH // BOARD_COLS   # size (in pixels) of one cell in the grid
CIRCLE_RADIUS = SQUARE_SIZE // 3    # radius of O
CIRCLE_WIDTH = 15                   # thickness of the circle outline
CROSS_WIDTH = 25                    # thickness of the cross lines
SPACE = SQUARE_SIZE // 4            # padding from cell border for crosses

# Top-left offset of the playable grid inside the board container
BOARD_LEFT = OUTER_MARGIN + INNER_MARGIN
BOARD_TOP = OUTER_MARGIN + INNER_MARGIN

# Colour configuration (RGB tuples)
RED = (255, 0, 0)
BG_COLOUR = (255, 255, 255)              # background and inner boxes (white)
PANEL_BG_COLOUR = (0, 0, 0)              # black background for the panel
LINE_COLOUR = (0, 0, 0)                  # grid and borders (black)
CIRCLE_COLOUR = (0, 105, 146)            # O colour (blue-ish)
CROSS_COLOUR = (128, 0, 32)              # X colour (dark red)
TURN_HIGHLIGHT_COLOUR = (173, 216, 230)  # light blue highlight colour

# Alpha value for transparent highlight overlay in Ultimate mode
ULTIMATE_HIGHLIGHT_ALPHA = 60  # 0 = fully transparent, 255 = fully opaque

# Create the main window and base drawing surface
screen = pg.display.set_mode((WINDOW_WIDTH, HEIGHT))
pg.display.set_caption('TIC TAC TOE')
screen.fill(BG_COLOUR)

# Classic mode board (2D NumPy array), resized when switching classic board size
board = np.zeros((BOARD_ROWS, BOARD_COLS))

# Scores across games (O = player 1, X = player 2)
score_circle = 0
score_cross = 0

# State for the end-of-game overlay (small popup in the middle of the board)
end_screen_active = False
end_main_text = ""  # main line, e.g. "Player O won!"
end_sub_text = ""   # sub line, e.g. "Player O leads by 2 points."

# Game mode flag: "classic" (3x3, 4x4, 5x5) or "ultimate"
game_mode = "classic"

# ---------------------------------------------------------------------------
# Ultimate Tic Tac Toe state
# ---------------------------------------------------------------------------

# Outer structure: 3x3 grid of mini-boards (this is the "big" 3x3)
ULTIMATE_BIG = 3
# Each mini-board is itself a 3x3 grid
ULTIMATE_SMALL = 3

# ultimate_boards[big_row][big_col] is a 3x3 mini-board
ultimate_boards = None
# ultimate_status tracks the result of each mini-board:
# 0 = undecided, 1 = won by O, 2 = won by X, -1 = draw
ultimate_status = None

# Active big board in Ultimate mode:
# (active_big_row, active_big_col) tells us which mini-board is forced next.
# None means: free choice among playable mini-boards.
active_big_row = None
active_big_col = None


def init_ultimate_state():
    """Initialise or reset all Ultimate Tic Tac Toe structures.

    This function sets up the data for Ultimate mode:
    - ultimate_boards becomes a 3x3 grid of 3x3 mini-boards full of zeros.
    - ultimate_status is a 3x3 grid that stores who won each mini-board.
    - active_big_row/active_big_col are reset so that initially there is
      no forced mini-board.

    It does not touch scores or the separate classic mode board.
    """
    global ultimate_boards, ultimate_status, active_big_row, active_big_col

    # 4D array: [big_row][big_col][small_row][small_col]
    ultimate_boards = np.zeros(
        (ULTIMATE_BIG, ULTIMATE_BIG, ULTIMATE_SMALL, ULTIMATE_SMALL),
        dtype=int,
    )

    # 2D array: tracks result of each mini-board (still 3x3)
    ultimate_status = np.zeros((ULTIMATE_BIG, ULTIMATE_BIG), dtype=int)

    # No forced mini-board at the start
    active_big_row = None
    active_big_col = None


def update_board_geometry():
    """Recompute geometry dependent on BOARD_COLS/BOARD_ROWS.

    This function is called whenever the board dimensions change:
    - It resets BOARD_LEFT / BOARD_TOP (just inside the outer box).
    - It recomputes SQUARE_SIZE based on how many columns we have.
    - It updates CIRCLE_RADIUS and SPACE so that shapes scale with the grid.
    """
    global BOARD_LEFT, BOARD_TOP, SQUARE_SIZE, CIRCLE_RADIUS, SPACE

    # Top-left of the grid inside the rounded outer board box
    BOARD_LEFT = OUTER_MARGIN + INNER_MARGIN
    BOARD_TOP = OUTER_MARGIN + INNER_MARGIN

    # Total space available for the grid area on the left side
    grid_size = WIDTH - 2 * (OUTER_MARGIN + INNER_MARGIN)

    # Cell size in pixels. We assume square cells, hence // BOARD_COLS.
    SQUARE_SIZE = grid_size // BOARD_COLS

    # Recalculate dependent sizes so symbols scale with the grid
    CIRCLE_RADIUS = SQUARE_SIZE // 3
    SPACE = SQUARE_SIZE // 4


def set_board_size(size):
    """Switch classic mode to a given square board size and recompute geometry.

    Args:
        size (int): Number of rows and columns for the classic board.
                    Valid values here: 3, 4 or 5.

    Side effects:
        - Updates BOARD_ROWS and BOARD_COLS.
        - Resets the classic `board` array to zeros with the new size.
        - Adjusts WIN_CONDITION and LINE_WIDTH depending on the size.
        - Calls update_board_geometry() to adapt all geometry.
    """
    global BOARD_ROWS, BOARD_COLS, board, WIN_CONDITION, LINE_WIDTH

    BOARD_ROWS = size
    BOARD_COLS = size
    board = np.zeros((BOARD_ROWS, BOARD_COLS))

    # Adjust win condition and line thickness for different board sizes
    if size == 5:
        WIN_CONDITION = 4  # on 5x5 you need 4 in a row (5 is too hard)
        LINE_WIDTH = 5
    elif size == 4:
        WIN_CONDITION = 3
        LINE_WIDTH = 5
    else:
        WIN_CONDITION = 3
        LINE_WIDTH = 6

    update_board_geometry()


def draw_board_container():
    """Draw the rounded rectangle that visually contains the board area.

    This is the big white rounded rectangle on the left where either:
    - the classic grid is drawn, or
    - the Ultimate grid is drawn.
    """
    box_x = OUTER_MARGIN
    box_y = OUTER_MARGIN
    box_width = WIDTH - 2 * OUTER_MARGIN
    box_height = HEIGHT - 2 * OUTER_MARGIN

    box_rect = pg.Rect(box_x, box_y, box_width, box_height)

    # First fill white, then draw a black border
    pg.draw.rect(screen, BG_COLOUR, box_rect, border_radius=BOARD_BOX_RADIUS)
    pg.draw.rect(screen, LINE_COLOUR, box_rect, 2, border_radius=BOARD_BOX_RADIUS)


def draw_lines():
    """Draw the classic grid lines for the current board size.

    We assume update_board_geometry() has already been called.
    So SQUARE_SIZE, BOARD_ROWS and BOARD_COLS are up to date.
    """
    grid_width = SQUARE_SIZE * BOARD_COLS
    grid_height = SQUARE_SIZE * BOARD_ROWS

    # Horizontal grid lines
    for row in range(1, BOARD_ROWS):
        y = BOARD_TOP + row * SQUARE_SIZE
        pg.draw.line(
            screen,
            LINE_COLOUR,
            (BOARD_LEFT, y),
            (BOARD_LEFT + grid_width, y),
            LINE_WIDTH,
        )

    # Vertical grid lines
    for col in range(1, BOARD_COLS):
        x = BOARD_LEFT + col * SQUARE_SIZE
        pg.draw.line(
            screen,
            LINE_COLOUR,
            (x, BOARD_TOP),
            (x, BOARD_TOP + grid_height),
            LINE_WIDTH,
        )


def draw_figures():
    """Draw O and X symbols for classic mode on the current board.

    Uses the global `board` array:
        0 = empty, 1 = O (circle), 2 = X (cross).

    For each cell that is not empty, we compute the cell center and draw
    the appropriate shape.
    """
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS):
            center_x = int(BOARD_LEFT + col * SQUARE_SIZE + SQUARE_SIZE // 2)
            center_y = int(BOARD_TOP + row * SQUARE_SIZE + SQUARE_SIZE // 2)

            if board[row][col] == 1:
                # Draw a hollow circle for player O
                pg.draw.circle(
                    screen,
                    CIRCLE_COLOUR,
                    (center_x, center_y),
                    CIRCLE_RADIUS,
                    CIRCLE_WIDTH,
                )
            elif board[row][col] == 2:
                # Draw a cross as two diagonal lines for player X
                pg.draw.line(
                    screen,
                    CROSS_COLOUR,
                    (BOARD_LEFT + col * SQUARE_SIZE + SPACE,
                     BOARD_TOP + row * SQUARE_SIZE + SQUARE_SIZE - SPACE),
                    (BOARD_LEFT + col * SQUARE_SIZE + SQUARE_SIZE - SPACE,
                     BOARD_TOP + row * SQUARE_SIZE + SPACE),
                    CROSS_WIDTH,
                )
                pg.draw.line(
                    screen,
                    CROSS_COLOUR,
                    (BOARD_LEFT + col * SQUARE_SIZE + SPACE,
                     BOARD_TOP + row * SQUARE_SIZE + SPACE),
                    (BOARD_LEFT + col * SQUARE_SIZE + SQUARE_SIZE - SPACE,
                     BOARD_TOP + row * SQUARE_SIZE + SQUARE_SIZE - SPACE),
                    CROSS_WIDTH,
                )


def draw_ultimate_grid():
    """Draw the outer 3x3 grid and the inner light-grey mini-grids.

    The outer grid is the 3x3 layout of mini-boards (thicker lines).
    Inside each big cell we draw a 3x3 grid (thin, light-grey lines)
    to show the smaller board structure.
    """
    # Outer 3x3 grid for the big boards
    grid_width = SQUARE_SIZE * 3
    grid_height = SQUARE_SIZE * 3

    # Big horizontal grid lines
    for row in range(1, 3):
        y = BOARD_TOP + row * SQUARE_SIZE
        pg.draw.line(screen, LINE_COLOUR, (BOARD_LEFT, y),
                     (BOARD_LEFT + grid_width, y), LINE_WIDTH)

    # Big vertical grid lines
    for col in range(1, 3):
        x = BOARD_LEFT + col * SQUARE_SIZE
        pg.draw.line(screen, LINE_COLOUR, (x, BOARD_TOP),
                     (x, BOARD_TOP + grid_height), LINE_WIDTH)

    # Inner mini-grid lines in each big cell (light grey)
    small_size = SQUARE_SIZE // 3  # one small cell inside a big board
    inner_colour = (200, 200, 200)
    inner_thickness = 2

    for big_row in range(3):
        for big_col in range(3):
            # Top-left corner of this big mini-board
            big_left = BOARD_LEFT + big_col * SQUARE_SIZE
            big_top = BOARD_TOP + big_row * SQUARE_SIZE

            # Margin inside the big cell so the mini-grid doesn't touch the border
            cell_margin = small_size // 5

            # Vertical inner lines (inside each big cell)
            for i in range(1, 3):
                x = big_left + i * small_size
                pg.draw.line(
                    screen,
                    inner_colour,
                    (x, big_top + cell_margin),
                    (x, big_top + SQUARE_SIZE - cell_margin),
                    inner_thickness,
                )

            # Horizontal inner lines (inside each big cell)
            for i in range(1, 3):
                y = big_top + i * small_size
                pg.draw.line(
                    screen,
                    inner_colour,
                    (big_left + cell_margin, y),
                    (big_left + SQUARE_SIZE - cell_margin, y),
                    inner_thickness,
                )


def draw_ultimate_highlight():
    """Draw a transparent highlight overlay for allowed big boards.

    In Ultimate mode, players are often forced to play in a specific mini-board.

    Rules for highlight:
    - If active_big_row / active_big_col is set and that mini-board is still
      undecided, only that big board is highlighted.
    - If there is no forced board, we highlight all mini-boards that are
      still undecided and not full.

    Technically, we draw a semi-transparent light-blue rectangle on top of
    the chosen big boards.
    """
    if game_over:
        # No highlight if the game is already over
        return

    if ultimate_boards is None or ultimate_status is None:
        # Safety check: Ultimate has not been initialised yet
        return

    cell_size_big = SQUARE_SIZE  # one big board is one classic cell in size
    boards_to_highlight = []     # list of (big_row, big_col) to highlight

    if active_big_row is not None and active_big_col is not None:
        # There is a forced mini-board → we only highlight that one,
        # but only if it is still undecided.
        if ultimate_status[active_big_row][active_big_col] == 0:
            boards_to_highlight.append((active_big_row, active_big_col))
    else:
        # No forced board → we highlight all mini-boards that:
        # - have status 0 (not won or drawn yet), and
        # - are not completely full.
        for br in range(ULTIMATE_BIG):
            for bc in range(ULTIMATE_BIG):
                if ultimate_status[br][bc] == 0 and not mini_board_full(ultimate_boards[br][bc]):
                    boards_to_highlight.append((br, bc))

    # Now actually draw a semi-transparent rectangle over each allowed big board
    for br, bc in boards_to_highlight:
        left = BOARD_LEFT + bc * cell_size_big
        top = BOARD_TOP + br * cell_size_big

        # New Surface with alpha channel for transparency
        surf = pg.Surface((cell_size_big, cell_size_big), pg.SRCALPHA)

        # Fill surface with light blue + alpha (transparency)
        surf.fill((*TURN_HIGHLIGHT_COLOUR, ULTIMATE_HIGHLIGHT_ALPHA))

        # Blit highlight on top of the board area
        screen.blit(surf, (left, top))


def draw_ultimate_figures():
    """Draw all marks for Ultimate Tic Tac Toe (small and large).

    There are two layers of drawing here:

    1. Inside each mini-board (3x3), we draw small O/X symbols for every move.
    2. If a mini-board is already decided (won by O/X), we draw a big O/X
       symbol over the whole big cell and skip drawing the small ones there.

    This function reads from:
    - `ultimate_boards` for the small cell content.
    - `ultimate_status` for whether a mini-board is won/drawn/undecided.
    """
    if ultimate_boards is None or ultimate_status is None:
        # Ultimate mode not initialised yet → nothing to draw
        return

    big_size = SQUARE_SIZE           # size of one big mini-board (in pixels)
    small_size = big_size // 3       # size of one small cell in the mini-board
    small_circle_width = 3           # thickness for small O
    small_cross_width = 3            # thickness for small X
    small_space = small_size // 4    # padding inside a small cell for the cross
    big_space = big_size // 4        # padding for a big cross in a decided board

    # Iterate over every big board (3x3 layout)
    for br in range(ULTIMATE_BIG):
        for bc in range(ULTIMATE_BIG):
            status = ultimate_status[br][bc]

            # Top-left of this big cell on the main board
            big_left = BOARD_LEFT + bc * big_size
            big_top = BOARD_TOP + br * big_size

            # If mini-board is already decided, draw one big symbol in the center
            if status in (1, 2):
                center_x = big_left + big_size // 2
                center_y = big_top + big_size // 2

                if status == 1:
                    # Big circle for player O
                    pg.draw.circle(
                        screen,
                        CIRCLE_COLOUR,
                        (center_x, center_y),
                        big_size // 3,
                        CIRCLE_WIDTH,
                    )
                else:
                    # Big cross for player X
                    pg.draw.line(
                        screen,
                        CROSS_COLOUR,
                        (big_left + big_space, big_top + big_space),
                        (big_left + big_size - big_space, big_top + big_size - big_space),
                        CROSS_WIDTH,
                    )
                    pg.draw.line(
                        screen,
                        CROSS_COLOUR,
                        (big_left + big_space, big_top + big_size - big_space),
                        (big_left + big_size - big_space, big_top + big_space),
                        CROSS_WIDTH,
                    )
                # Skip drawing small marks in a decided mini-board
                continue

            # Otherwise: mini-board is undecided → we draw small symbols
            mini = ultimate_boards[br][bc]

            for sr in range(ULTIMATE_SMALL):
                for sc in range(ULTIMATE_SMALL):
                    val = mini[sr][sc]
                    if val == 0:
                        # Empty small cell → nothing to draw
                        continue

                    # Compute center of the small cell inside this big board
                    center_x = int(big_left + sc * small_size + small_size // 2)
                    center_y = int(big_top + sr * small_size + small_size // 2)

                    if val == 1:
                        # Small O
                        pg.draw.circle(
                            screen,
                            CIRCLE_COLOUR,
                            (center_x, center_y),
                            small_size // 3,
                            small_circle_width,
                        )
                    elif val == 2:
                        # Small X (two diagonals inside the small cell)
                        pg.draw.line(
                            screen,
                            CROSS_COLOUR,
                            (big_left + sc * small_size + small_space,
                             big_top + sr * small_size + small_size - small_space),
                            (big_left + sc * small_size + small_size - small_space,
                             big_top + sr * small_size + small_space),
                            small_cross_width,
                        )
                        pg.draw.line(
                            screen,
                            CROSS_COLOUR,
                            (big_left + sc * small_size + small_space,
                             big_top + sr * small_size + small_space),
                            (big_left + sc * small_size + small_size - small_space,
                             big_top + sr * small_size + small_size - small_space),
                            small_cross_width,
                        )


def mark_square(row, col, player):
    """Mark a cell in the classic board for the given player.

    Args:
        row (int): Row index of the chosen cell.
        col (int): Column index of the chosen cell.
        player (int): 1 for O, 2 for X.

    This just writes the player's number into the `board` array.
    """
    board[row][col] = player


def available_square(row, col):
    """Return True if a cell in the classic board is currently empty."""
    return board[row][col] == 0


def is_board_full():
    """Return True if there are no empty cells left in the classic board.

    We simply scan through all cells and check if any of them is still 0.
    If all cells are non-zero, the board is full.
    """
    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS):
            if board[row][col] == 0:
                return False
    return True


def mini_board_full(mini_board):
    """Return True if a 3x3 mini-board is full (contains no zeros).

    This is used in Ultimate mode to see if a mini-board is "done"
    (even if it is a draw and has no winner).
    """
    return not (mini_board == 0).any()


def draw_winning_segment(start_row, start_col, dr, dc, length, player):
    """Draw a line across the winning sequence in classic mode.

    Args:
        start_row (int): Row index of the first cell in the sequence.
        start_col (int): Column index of the first cell in the sequence.
        dr (int): Row direction step (0, 1, or -1).
        dc (int): Column direction step (0, 1, or -1).
        length (int): Number of cells in the winning sequence.
        player (int): 1 for O, 2 for X (used to choose the colour).

    We simply compute the coordinates of the first and last cell center
    and draw a thick line between them.
    """
    # Center of the first cell
    x1 = BOARD_LEFT + start_col * SQUARE_SIZE + SQUARE_SIZE // 2
    y1 = BOARD_TOP + start_row * SQUARE_SIZE + SQUARE_SIZE // 2

    # Compute the last cell in the winning line
    end_row = start_row + (length - 1) * dr
    end_col = start_col + (length - 1) * dc

    # Center of the last cell
    x2 = BOARD_LEFT + end_col * SQUARE_SIZE + SQUARE_SIZE // 2
    y2 = BOARD_TOP + end_row * SQUARE_SIZE + SQUARE_SIZE // 2

    # Colour depends on which player won
    colour = CIRCLE_COLOUR if player == 1 else CROSS_COLOUR

    pg.draw.line(screen, colour, (x1, y1), (x2, y2), 15)


def check_win(player):
    """Check whether the given player has won in classic mode.

    Args:
        player (int): 1 for O, 2 for X.

    Returns:
        bool: True if the player has a winning sequence on the classic board.

    The function scans the `board` for WIN_CONDITION consecutive marks in:
    - horizontal direction
    - vertical direction
    - main diagonal
    - anti-diagonal

    If a win is found, we call draw_winning_segment() to show the winning line.
    """
    # Directions we need to check: right, down, diagonal down-right, diagonal up-right
    directions = [
        (0, 1),   # horizontal
        (1, 0),   # vertical
        (1, 1),   # main diagonal
        (-1, 1),  # anti-diagonal
    ]

    for row in range(BOARD_ROWS):
        for col in range(BOARD_COLS):
            if board[row][col] != player:
                # This is not the current player's mark → skip
                continue

            for dr, dc in directions:
                # Compute where the line would end if we start here
                end_row = row + (WIN_CONDITION - 1) * dr
                end_col = col + (WIN_CONDITION - 1) * dc

                # If the end position is outside the board, this direction is not valid
                if not (0 <= end_row < BOARD_ROWS and 0 <= end_col < BOARD_COLS):
                    continue

                # Now we actually check all cells in the potential line
                win = True
                for k in range(1, WIN_CONDITION):
                    nr = row + k * dr
                    nc = col + k * dc
                    if board[nr][nc] != player:
                        win = False
                        break

                if win:
                    # Draw a line over the winning sequence and return True
                    draw_winning_segment(row, col, dr, dc, WIN_CONDITION, player)
                    return True

    # No winning line found
    return False


def has_win_in_array(arr, win_condition, player):
    """Generic win check on a 2D NumPy array (used for Ultimate mode).

    Args:
        arr (np.ndarray): 2D array of integers representing marks.
        win_condition (int): Number of marks in a row needed to win.
        player (int): Value representing the player (1 or 2).

    Returns:
        bool: True if the player has `win_condition` in a row somewhere in `arr`.

    This is basically the same logic as check_win(), but we keep it generic
    so we can use it both for:
    - a 3x3 mini-board, and
    - the 3x3 meta-board in Ultimate mode.
    """
    rows, cols = arr.shape
    directions = [
        (0, 1),
        (1, 0),
        (1, 1),
        (-1, 1),
    ]

    for row in range(rows):
        for col in range(cols):
            if arr[row][col] != player:
                continue

            for dr, dc in directions:
                end_row = row + (win_condition - 1) * dr
                end_col = col + (win_condition - 1) * dc

                if not (0 <= end_row < rows and 0 <= end_col < cols):
                    continue

                win = True
                for k in range(1, win_condition):
                    nr = row + k * dr
                    nc = col + k * dc
                    if arr[nr][nc] != player:
                        win = False
                        break

                if win:
                    return True

    return False


def draw_right_panel():
    """Draw the right-hand info panel with scores, rules and buttons.

    The panel contains:
    - A title ("TIC TAC TOE").
    - Two scoreboard boxes (for O and X), with a blue highlight for the active player.
    - A rules box, which depends on the current `game_mode`.
    - Three buttons at the bottom: reset score, restart game, back to menu.

    We also store the Rects of the buttons in global variables so that the
    main event loop can detect mouse clicks on them.
    """
    global menu_button_rect, reset_button_rect, reset_score_button_rect

    # X coordinate where the panel begins (right of the board area)
    panel_area_x = WIDTH

    # Clear the whole panel area to white before drawing the panel box
    pg.draw.rect(screen, BG_COLOUR, (panel_area_x, 0, PANEL_WIDTH, HEIGHT))

    # Outer black panel box
    outer_x = panel_area_x + OUTER_MARGIN
    outer_y = OUTER_MARGIN
    outer_width = PANEL_WIDTH - 2 * OUTER_MARGIN
    outer_height = HEIGHT - 2 * OUTER_MARGIN
    panel_outer_rect = pg.Rect(outer_x, outer_y, outer_width, outer_height)

    pg.draw.rect(screen, PANEL_BG_COLOUR, panel_outer_rect, border_radius=PANEL_BOX_RADIUS)

    # Inner content area (white background) inside the black panel
    inner_x = panel_outer_rect.x + INNER_MARGIN
    inner_y = panel_outer_rect.y + INNER_MARGIN
    inner_width = panel_outer_rect.width - 2 * INNER_MARGIN
    inner_height = panel_outer_rect.height - 2 * INNER_MARGIN

    # Fonts for title, normal text and scores
    title_font = pg.font.SysFont(None, 40)
    small_font = pg.font.SysFont(None, 24)
    score_font = pg.font.SysFont(None, 28)

    # --- Title at the top ---
    title_text = title_font.render('TIC TAC TOE', True, BG_COLOUR)
    title_rect = title_text.get_rect(center=(panel_outer_rect.centerx, inner_y + 20))
    screen.blit(title_text, title_rect)

    # --- Scoreboard boxes (O on the left, X on the right) ---
    box_width = (inner_width - 20) // 2
    box_height = 40
    box_y = title_rect.bottom + 20

    circle_rect = pg.Rect(inner_x, box_y, box_width, box_height)
    cross_rect = pg.Rect(circle_rect.right + 20, box_y, box_width, box_height)

    # Highlight the box of the active player (only if game is not over)
    if not game_over:
        if player == 1:
            circle_fill_colour = TURN_HIGHLIGHT_COLOUR  # O's turn
            cross_fill_colour = BG_COLOUR
        else:
            circle_fill_colour = BG_COLOUR
            cross_fill_colour = TURN_HIGHLIGHT_COLOUR  # X's turn
    else:
        # No highlight once the game is over
        circle_fill_colour = BG_COLOUR
        cross_fill_colour = BG_COLOUR

    # Fill the boxes and draw outlines
    pg.draw.rect(screen, circle_fill_colour, circle_rect, border_radius=5)
    pg.draw.rect(screen, cross_fill_colour, cross_rect, border_radius=5)

    pg.draw.rect(screen, LINE_COLOUR, circle_rect, 2, border_radius=5)
    pg.draw.rect(screen, LINE_COLOUR, cross_rect, 2, border_radius=5)

    # Render score text "O: X", "X: Y"
    circle_text = score_font.render(f'O: {score_circle}', True, LINE_COLOUR)
    cross_text = score_font.render(f'X: {score_cross}', True, LINE_COLOUR)

    circle_text_rect = circle_text.get_rect(center=circle_rect.center)
    cross_text_rect = cross_text.get_rect(center=cross_rect.center)

    screen.blit(circle_text, circle_text_rect)
    screen.blit(cross_text, cross_text_rect)

    # --- Rules box ---
    if game_mode == "classic":
        rules_lines = [
            'Players move alternately.',
            f'Get {WIN_CONDITION} in a row to win.',
            'Blue box shows whose turn it is.',
        ]
    else:
        # Short instructions for Ultimate mode
        rules_lines = [
            'Play in the small board',
            'matching the last move.',
            'Blue shows where to play',
            'and whose turn it is.',
            'Win 3 small boards in a row.',
        ]

    rules_box_x = inner_x
    rules_box_y = circle_rect.bottom + 25
    rules_box_width = inner_width
    rules_box_height = 165  # tall enough even for Ultimate rules

    # Draw white box with black border for the rules
    pg.draw.rect(
        screen,
        BG_COLOUR,
        (rules_box_x, rules_box_y, rules_box_width, rules_box_height),
        border_radius=5,
    )
    pg.draw.rect(
        screen,
        LINE_COLOUR,
        (rules_box_x, rules_box_y, rules_box_width, rules_box_height),
        2,
        border_radius=5,
    )

    # Place each rules line under each other in the rules box
    start_y = rules_box_y + 10
    line_spacing = 24

    for i, text in enumerate(rules_lines):
        line_surface = small_font.render(text, True, LINE_COLOUR)
        line_rect = line_surface.get_rect()
        line_rect.centerx = rules_box_x + rules_box_width // 2
        line_rect.top = start_y + i * line_spacing
        screen.blit(line_surface, line_rect)

    # --- Buttons at the bottom (Reset score, Restart game, Menu) ---
    button_width = inner_width
    button_height = 40
    button_gap = 10

    # Layout: three buttons stacked from bottom to top inside the panel
    menu_y = panel_outer_rect.bottom - INNER_MARGIN - button_height
    reset_y = menu_y - button_gap - button_height
    reset_score_y = reset_y - button_gap - button_height

    # Create rects so we can detect clicks later
    reset_score_button_rect = pg.Rect(inner_x, reset_score_y, button_width, button_height)
    reset_button_rect = pg.Rect(inner_x, reset_y, button_width, button_height)
    menu_button_rect = pg.Rect(inner_x, menu_y, button_width, button_height)

    # Draw the button backgrounds and borders
    for rect in (reset_score_button_rect, reset_button_rect, menu_button_rect):
        pg.draw.rect(screen, BG_COLOUR, rect, border_radius=5)
        pg.draw.rect(screen, LINE_COLOUR, rect, 2, border_radius=5)

    # Render the button labels
    reset_score_text = small_font.render('Reset score', True, LINE_COLOUR)
    reset_text = small_font.render('Restart game', True, LINE_COLOUR)
    menu_text = small_font.render('Menu', True, LINE_COLOUR)

    # Center the text inside each button
    reset_score_text_rect = reset_score_text.get_rect(center=reset_score_button_rect.center)
    reset_text_rect = reset_text.get_rect(center=reset_button_rect.center)
    menu_text_rect = menu_text.get_rect(center=menu_button_rect.center)

    # Blit the labels
    screen.blit(reset_score_text, reset_score_text_rect)
    screen.blit(reset_text, reset_text_rect)
    screen.blit(menu_text, menu_text_rect)


def draw_end_overlay():
    """Draw a popup in the center of the board for win/draw messages.

    We only draw this if `end_screen_active` is True.
    It shows:
    - `end_main_text` (e.g. "Player O won!")
    - `end_sub_text`  (e.g. "Player O leads by 1 point.")
    """
    if not end_screen_active:
        return

    # Make the overlay a rectangle that is 60% of the board width and 25% of the height
    overlay_width = int(WIDTH * 0.6)
    overlay_height = int(HEIGHT * 0.25)

    # Center it on the board area
    x = (WIDTH - overlay_width) // 2
    y = (HEIGHT - overlay_height) // 2

    rect = pg.Rect(x, y, overlay_width, overlay_height)

    # Draw a black box with a white border
    pg.draw.rect(screen, (0, 0, 0), rect, border_radius=15)
    pg.draw.rect(screen, BG_COLOUR, rect, 2, border_radius=15)

    font_main = pg.font.SysFont(None, 40)
    font_sub = pg.font.SysFont(None, 28)

    # Render the main and sub texts
    main_surface = font_main.render(end_main_text, True, BG_COLOUR)
    sub_surface = font_sub.render(end_sub_text, True, BG_COLOUR)

    # Position the texts inside the overlay box
    main_rect = main_surface.get_rect(center=(rect.centerx, rect.centery - 15))
    sub_rect = sub_surface.get_rect(center=(rect.centerx, rect.centery + 20))

    screen.blit(main_surface, main_rect)
    screen.blit(sub_surface, sub_rect)


def restart():
    """Reset the current game while keeping accumulated scores.

    What this function does:
    - Clears and redraws the left board area.
    - For classic mode:
        - reuses the chosen board size,
        - clears the board array,
        - redraws the grid.
    - For Ultimate mode:
        - sets BOARD_ROWS/COLS to 3,
        - resets the Ultimate structures,
        - redraws the Ultimate grid.
    - Picks a random starting player (O or X).
    - Resets game_over and the end overlay.
    - Redraws the right panel.
    """
    global player, game_over, current_screen, end_screen_active
    global board, ultimate_boards, ultimate_status, active_big_row, active_big_col, BOARD_ROWS, BOARD_COLS

    # Clear the whole board area on the left
    pg.draw.rect(screen, BG_COLOUR, (0, 0, WIDTH, HEIGHT))

    # Draw the outer container again
    draw_board_container()

    if game_mode == "classic":
        # Classic board: update geometry (in case of 3x3/4x4/5x5) and draw grid
        update_board_geometry()
        draw_lines()

        # Reset classic board positions to 0 (empty)
        for row in range(BOARD_ROWS):
            for col in range(BOARD_COLS):
                board[row][col] = 0
    else:
        # Ultimate Tic Tac Toe: always 3x3 layout of big boards
        BOARD_ROWS = 3
        BOARD_COLS = 3
        update_board_geometry()
        init_ultimate_state()
        draw_ultimate_grid()

    # Randomly choose starting player: 1 = O, 2 = X
    player = random.choice([1, 2])

    game_over = False
    end_screen_active = False
    current_screen = "game"

    # Draw the panel once for the fresh game
    draw_right_panel()

    # In Ultimate mode we also draw the initial highlight (all playable boards)
    # and any figures (at the start there are none).
    if game_mode == "ultimate":
        draw_ultimate_highlight()
        draw_ultimate_figures()


def draw_menu():
    """Draw the main menu screen for selecting the game mode.

    The menu shows:
    - A big centered title.
    - Three horizontal boxes for 3x3 / 4x4 / 5x5 classic modes.
    - One big box below for Ultimate Tic Tac Toe.

    We store the button rectangles in global variables so clicks can be
    detected in the event loop.
    """
    global play_3_button_rect, play_4_button_rect, play_5_button_rect, ultimate_button_rect

    # Fill entire window with black as background for the menu
    screen.fill(PANEL_BG_COLOUR)

    # Fonts for title and button labels
    title_font = pg.font.SysFont(None, 90)
    option_font = pg.font.SysFont(None, 50)

    # --- Title ---
    title_text = title_font.render('TIC TAC TOE', True, BG_COLOUR)
    title_rect = title_text.get_rect(center=(WINDOW_WIDTH // 2, HEIGHT // 3))
    screen.blit(title_text, title_rect)

    # --- Boxes for 3x3, 4x4, 5x5 ---
    box_width = 200
    box_height = 90

    # Compute the horizontal space for the three boxes across the window
    left_margin = int(WINDOW_WIDTH * 0.15)
    right_margin = left_margin
    usable_width = WINDOW_WIDTH - left_margin - right_margin

    total_boxes_width = 3 * box_width
    if usable_width > total_boxes_width:
        # Space left over is turned into "gap" between boxes
        gap = (usable_width - total_boxes_width) // 2
    else:
        # Fallback if window is too small (should not really happen here)
        gap = 20

    row_center_y = int(HEIGHT * 0.6)

    # Left positions for the three classic mode buttons
    box1_left = left_margin
    box2_left = box1_left + box_width + gap
    box3_left = box2_left + box_width + gap

    play_3_button_rect = pg.Rect(
        box1_left,
        row_center_y - box_height // 2,
        box_width,
        box_height,
    )
    play_4_button_rect = pg.Rect(
        box2_left,
        row_center_y - box_height // 2,
        box_width,
        box_height,
    )
    play_5_button_rect = pg.Rect(
        box3_left,
        row_center_y - box_height // 2,
        box_width,
        box_height,
    )

    # Draw the three white boxes with black border
    for rect in (play_3_button_rect, play_4_button_rect, play_5_button_rect):
        pg.draw.rect(screen, BG_COLOUR, rect, border_radius=12)
        pg.draw.rect(screen, LINE_COLOUR, rect, 3, border_radius=12)

    # Render "3x3", "4x4", "5x5"
    text_3 = option_font.render('3x3', True, LINE_COLOUR)
    text_4 = option_font.render('4x4', True, LINE_COLOUR)
    text_5 = option_font.render('5x5', True, LINE_COLOUR)

    text_3_rect = text_3.get_rect(center=play_3_button_rect.center)
    text_4_rect = text_4.get_rect(center=play_4_button_rect.center)
    text_5_rect = text_5.get_rect(center=play_5_button_rect.center)

    screen.blit(text_3, text_3_rect)
    screen.blit(text_4, text_4_rect)
    screen.blit(text_5, text_5_rect)

    # --- Big box for Ultimate Tic Tac Toe ---
    ultimate_top = play_3_button_rect.bottom + 40
    ultimate_left = play_3_button_rect.left
    ultimate_right = play_5_button_rect.right
    ultimate_width = ultimate_right - ultimate_left
    ultimate_height = 100

    ultimate_button_rect = pg.Rect(
        ultimate_left,
        ultimate_top,
        ultimate_width,
        ultimate_height,
    )

    # Draw the big Ultimate button
    pg.draw.rect(screen, BG_COLOUR, ultimate_button_rect, border_radius=12)
    pg.draw.rect(screen, LINE_COLOUR, ultimate_button_rect, 3, border_radius=12)

    ultimate_text = option_font.render('Ultimate Tic Tac Toe', True, LINE_COLOUR)
    ultimate_text_rect = ultimate_text.get_rect(center=ultimate_button_rect.center)
    screen.blit(ultimate_text, ultimate_text_rect)


# ---------------------------------------------------------------------------
# Global state for the current run
# ---------------------------------------------------------------------------

# Placeholder player; the real starting player is chosen in restart()
player = 1
game_over = False

# Which screen is currently shown: "menu" or "game"
current_screen = "menu"

# Menu button rectangles (initialised when draw_menu() runs)
play_3_button_rect = None
play_4_button_rect = None
play_5_button_rect = None
ultimate_button_rect = None

# Panel button rectangles (set when draw_right_panel() runs)
menu_button_rect = None
reset_button_rect = None
reset_score_button_rect = None

# Initial geometry and initial menu screen
update_board_geometry()
draw_menu()

# ---------------------------------------------------------------------------
# Main event loop
# ---------------------------------------------------------------------------

while True:
    # Pygame event loop: we check all events (mouse, key, quit, etc.)
    for event in pg.event.get():
        if event.type == pg.QUIT:
            # If the user clicks the window's close button, exit the program
            sys.exit()

        if current_screen == "menu":
            # --- Handle button clicks in the menu screen ---
            if event.type == pg.MOUSEBUTTONDOWN:
                mouseX = event.pos[0]
                mouseY = event.pos[1]

                # Classic mode choices
                if play_3_button_rect is not None and play_3_button_rect.collidepoint(mouseX, mouseY):
                    game_mode = "classic"
                    set_board_size(3)
                    restart()
                elif play_4_button_rect is not None and play_4_button_rect.collidepoint(mouseX, mouseY):
                    game_mode = "classic"
                    set_board_size(4)
                    restart()
                elif play_5_button_rect is not None and play_5_button_rect.collidepoint(mouseX, mouseY):
                    game_mode = "classic"
                    set_board_size(5)
                    restart()
                # Ultimate mode choice
                elif ultimate_button_rect is not None and ultimate_button_rect.collidepoint(mouseX, mouseY):
                    game_mode = "ultimate"
                    restart()

        elif current_screen == "game":
            # --- Game screen: handle mouse and keyboard input ---
            if event.type == pg.MOUSEBUTTONDOWN:
                mouseX = event.pos[0]
                mouseY = event.pos[1]

                # If the end overlay is active, any click restarts the game
                if game_over and end_screen_active:
                    restart()
                else:
                    # First check if one of the panel buttons was clicked
                    if reset_score_button_rect is not None and reset_score_button_rect.collidepoint(mouseX, mouseY):
                        # Reset only the scores, keep the current board state
                        score_circle = 0
                        score_cross = 0
                        draw_right_panel()
                    elif menu_button_rect is not None and menu_button_rect.collidepoint(mouseX, mouseY):
                        # Go back to menu (we redraw the menu screen)
                        current_screen = "menu"
                        draw_menu()
                    elif reset_button_rect is not None and reset_button_rect.collidepoint(mouseX, mouseY):
                        # Full restart of the current mode
                        restart()
                    elif not game_over:
                        # Only handle clicks on the board if the game is still running
                        if game_mode == "classic":
                            # --- Classic mode click handling ---

                            # Width and height of the grid area (in pixels)
                            grid_width = SQUARE_SIZE * BOARD_COLS
                            grid_height = SQUARE_SIZE * BOARD_ROWS

                            # Check if the click was inside the classic grid
                            if (BOARD_LEFT <= mouseX < BOARD_LEFT + grid_width and
                                    BOARD_TOP <= mouseY < BOARD_TOP + grid_height):

                                # Convert pixel coordinates to row/col indices
                                clicked_row = int((mouseY - BOARD_TOP) // SQUARE_SIZE)
                                clicked_col = int((mouseX - BOARD_LEFT) // SQUARE_SIZE)

                                # Extra safety: ensure row/col are inside the board
                                if 0 <= clicked_row < BOARD_ROWS and 0 <= clicked_col < BOARD_COLS:
                                    if available_square(clicked_row, clicked_col):
                                        # Place the current player's mark
                                        mark_square(clicked_row, clicked_col, player)

                                        # Check if this move wins the game
                                        if check_win(player):
                                            game_over = True

                                            # Update score for the winning player
                                            if player == 1:
                                                score_circle += 1
                                            else:
                                                score_cross += 1

                                            # Compute score difference for end message
                                            diff = score_circle - score_cross
                                            symbol = 'O' if player == 1 else 'X'
                                            end_main_text = f'Player {symbol} won!'

                                            # Create a nice message depending on score difference
                                            if diff > 0:
                                                leading_symbol = 'O'
                                                lead_points = diff
                                                point_word = "point" if lead_points == 1 else "points"
                                                end_sub_text = (
                                                    f'Player {leading_symbol} leads by {lead_points} {point_word}.'
                                                )
                                            elif diff < 0:
                                                leading_symbol = 'X'
                                                lead_points = -diff
                                                point_word = "point" if lead_points == 1 else "points"
                                                end_sub_text = (
                                                    f'Player {leading_symbol} leads by {lead_points} {point_word}.'
                                                )
                                            else:
                                                end_sub_text = 'The score is tied.'

                                            end_screen_active = True

                                        else:
                                            # No win yet → check for a draw
                                            if is_board_full():
                                                game_over = True
                                                diff = score_circle - score_cross
                                                end_main_text = 'Draw!'

                                                if diff > 0:
                                                    leading_symbol = 'O'
                                                    lead_points = diff
                                                    point_word = "point" if lead_points == 1 else "points"
                                                    end_sub_text = (
                                                        f'Player {leading_symbol} leads by {lead_points} {point_word}.'
                                                    )
                                                elif diff < 0:
                                                    leading_symbol = 'X'
                                                    lead_points = -diff
                                                    point_word = "point" if lead_points == 1 else "points"
                                                    end_sub_text = (
                                                        f'Player {leading_symbol} leads by {lead_points} {point_word}.'
                                                    )
                                                else:
                                                    end_sub_text = 'The score is tied.'

                                                end_screen_active = True
                                            else:
                                                # Switch to the other player (1 -> 2, 2 -> 1)
                                                player = player % 2 + 1

                                        # Redraw figures and panel after this move
                                        draw_figures()
                                        draw_right_panel()

                        else:
                            # --- Ultimate mode click handling ---

                            # The Ultimate grid is always 3x3 big boards
                            grid_width = SQUARE_SIZE * 3
                            grid_height = SQUARE_SIZE * 3

                            # Check if click is inside the Ultimate grid area
                            if (BOARD_LEFT <= mouseX < BOARD_LEFT + grid_width and
                                    BOARD_TOP <= mouseY < BOARD_TOP + grid_height):

                                big_size = SQUARE_SIZE
                                small_size = big_size // 3  # pixel size of one small cell (inside a big board)

                                # Mouse position relative to the top-left of the grid
                                rel_x = mouseX - BOARD_LEFT
                                rel_y = mouseY - BOARD_TOP

                                # Global indices from 0..8 (since we have a 9x9 logical grid)
                                global_col = int(rel_x // small_size)   # 0..8 (how many small cells from the left)
                                global_row = int(rel_y // small_size)   # 0..8 (how many small cells from the top)

                                # Determine which big mini-board was clicked
                                big_row = global_row // 3
                                big_col = global_col // 3

                                # Determine which small cell inside that mini-board was clicked
                                small_row = global_row % 3
                                small_col = global_col % 3

                                # Enforce the forced mini-board if one is active
                                if active_big_row is not None and active_big_col is not None:  # safety mechanism
                                    if big_row != active_big_row or big_col != active_big_col:
                                        # Click in the wrong mini-board -> ignore this click entirely
                                        continue

                                # Check if the chosen mini-board is still playable (status 0)
                                if ultimate_status[big_row][big_col] != 0:
                                    continue

                                # Check if the chosen small cell in that mini-board is empty
                                if ultimate_boards[big_row][big_col][small_row][small_col] != 0:
                                    continue

                                # Place the move in the mini-board (1 or 2)
                                ultimate_boards[big_row][big_col][small_row][small_col] = player

                                # Check if this mini-board is now won or drawn
                                if has_win_in_array(ultimate_boards[big_row][big_col], 3, player):
                                    # Mini-board won by current player
                                    ultimate_status[big_row][big_col] = player
                                elif mini_board_full(ultimate_boards[big_row][big_col]):
                                    # Mini-board full but no winner → treat as draw (-1)
                                    ultimate_status[big_row][big_col] = -1

                                # Check if the meta-board (3x3 of mini-boards) is won
                                meta = ultimate_status.copy()  # copy of the ultimate_status to check it
                                meta[meta < 0] = 0             # treat draws as 0 (empty) for win checks

                                if has_win_in_array(meta, 3, player):
                                    # Someone has won the meta-board → game over
                                    game_over = True

                                    # Update global score
                                    if player == 1:
                                        score_circle += 1
                                    else:
                                        score_cross += 1

                                    diff = score_circle - score_cross
                                    symbol = 'O' if player == 1 else 'X'
                                    end_main_text = f'Player {symbol} won!'

                                    if diff > 0:
                                        leading_symbol = 'O'
                                        lead_points = diff
                                        point_word = "point" if lead_points == 1 else "points"
                                        end_sub_text = (
                                            f'Player {leading_symbol} leads by {lead_points} {point_word}.'
                                        )
                                    elif diff < 0:
                                        leading_symbol = 'X'
                                        lead_points = -diff
                                        point_word = "point" if lead_points == 1 else "points"
                                        end_sub_text = (
                                            f'Player {leading_symbol} leads by {lead_points} {point_word}.'
                                        )
                                    else:
                                        end_sub_text = 'The score is tied.'

                                    end_screen_active = True

                                else:
                                    # No global win yet; check if all mini-boards are decided
                                    if not (ultimate_status == 0).any():  # if all boards are -1, 1 or 2
                                        game_over = True
                                        diff = score_circle - score_cross
                                        end_main_text = 'Draw!'

                                        if diff > 0:
                                            leading_symbol = 'O'
                                            lead_points = diff
                                            point_word = "point" if lead_points == 1 else "points"
                                            end_sub_text = (
                                                f'Player {leading_symbol} leads by {lead_points} {point_word}.'
                                            )
                                        elif diff < 0:
                                            leading_symbol = 'X'
                                            lead_points = -diff
                                            point_word = "point" if lead_points == 1 else "points"
                                            end_sub_text = (
                                                f'Player {leading_symbol} leads by {lead_points} {point_word}.'
                                            )
                                        else:
                                            end_sub_text = 'The score is tied.'

                                        end_screen_active = True
                                    else:
                                        # Game continues: next forced big board is the cell just chosen
                                        next_big_row = small_row
                                        next_big_col = small_col

                                        # If that mini-board is still playable, we force it next turn
                                        if (ultimate_status[next_big_row][next_big_col] == 0 and
                                                not mini_board_full(ultimate_boards[next_big_row][next_big_col])):
                                            active_big_row = next_big_row
                                            active_big_col = next_big_col
                                        else:
                                            # That mini-board is already decided/full → next player can choose freely
                                            active_big_row = None
                                            active_big_col = None

                                        # Swap player (1 -> 2, 2 -> 1)
                                        player = player % 2 + 1

                                # After each move, redraw the whole left side for Ultimate:
                                # clear board, draw outer container, grid, highlight, figures, panel.
                                pg.draw.rect(screen, BG_COLOUR, (0, 0, WIDTH, HEIGHT))
                                draw_board_container()
                                draw_ultimate_grid()
                                draw_ultimate_highlight()
                                draw_ultimate_figures()
                                draw_right_panel()

            # --- Keyboard shortcuts on the game screen ---
            if event.type == pg.KEYDOWN:
                if event.key == pg.K_r:
                    # 'r' for restart
                    restart()
                if event.key == pg.K_m:
                    # 'm' to go back to menu
                    current_screen = "menu"
                    draw_menu()

    # Draw overlay on top if active (this must come after drawing the board/panel)
    if current_screen == "game" and end_screen_active:
        draw_end_overlay()

    # Stopping point / flip: without this line the screen would never update.
    pg.display.update()