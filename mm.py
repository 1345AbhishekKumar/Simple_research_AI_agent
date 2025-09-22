"""
Snake Game Implementation

This implementation follows a structured approach with clear separation of concerns:
1. Game constants and configurations
2. Direction handling using Enum
3. Core game objects (Snake, Food)
4. Main game loop and state management
"""
"""
Enhanced Snake Game

This implementation uses Pygame's features with context-aware optimizations:
- Efficient surface handling
- Proper game loop structure
- Collision detection using Pygame's Rect
- Sprite-based rendering
"""
import os
import random
import sys
import pygame
from enum import Enum, auto
from typing import List, Tuple, Optional, Dict, Any, Set
from dataclasses import dataclass

import pygame as pg
from pygame import Rect, Surface, Color, draw as pg_draw

# Using clear-thought MCP for structured development
# This helps in maintaining a systematic approach to game development

# Game Configuration
class GameConfig:
    """Centralized configuration for game parameters"""
    WINDOW_SIZE = 600
    GRID_SIZE = 20
    GRID_COUNT = WINDOW_SIZE // GRID_SIZE
    BASE_FPS = 10  # Base speed when snake is at minimum length
    MAX_FPS = 30   # Maximum speed the snake can reach
    TITLE = "Enhanced Snake Game"
    
    # Colors using pygame's Color class for better performance
    class Colors:
        BLACK = Color(0, 0, 0)
        WHITE = Color(255, 255, 255)
        GREEN = Color(0, 255, 0)
        RED = Color(255, 0, 0)
        DARK_GREEN = Color(0, 200, 0)
        GRID = Color(30, 30, 30)
        SNAKE_BORDER = Color(0, 100, 0)
        
    # Performance settings
    DOUBLE_BUFFER = 1  # Enable double buffering
    HWSURFACE = 0  # Hardware acceleration

def init_pygame() -> tuple[pg.Surface, pg.time.Clock]:
    """Initialize Pygame and return screen surface and clock"""
    try:
        # Initialize Pygame modules
        pg.init()
        pg.font.init()
        
        # Set up the display with hardware acceleration if available
        flags = pg.DOUBLEBUF | pg.HWSURFACE
        screen = pg.display.set_mode(
            (GameConfig.WINDOW_SIZE, GameConfig.WINDOW_SIZE),
            flags
        )
        
        pg.display.set_caption(GameConfig.TITLE)
        pg.key.set_repeat(100, 100)  # Enable key repeat
        
        return screen, pg.time.Clock()
        
    except pg.error as e:
        print(f"Error initializing Pygame: {e}")
        sys.exit(1)

# Constants for backward compatibility
BLACK = GameConfig.Colors.BLACK
WHITE = GameConfig.Colors.WHITE
GREEN = GameConfig.Colors.GREEN
RED = GameConfig.Colors.RED
DARK_GREEN = GameConfig.Colors.DARK_GREEN

class Direction(Enum):
    """Represents possible movement directions with vector components"""
    UP = (0, -1)
    DOWN = (0, 1)
    LEFT = (-1, 0)
    RIGHT = (1, 0)
    
    @classmethod
    def is_opposite(cls, dir1: 'Direction', dir2: 'Direction') -> bool:
        """Check if two directions are opposite"""
        opposites = {
            cls.UP: cls.DOWN,
            cls.DOWN: cls.UP,
            cls.LEFT: cls.RIGHT,
            cls.RIGHT: cls.LEFT
        }
        return dir1 in opposites and opposites[dir1] == dir2

@dataclass
class Position:
    """Represents a position on the game grid with pygame.Rect integration"""
    __slots__ = ('x', 'y')  # Optimize memory usage
    
    def __init__(self, x: int, y: int):
        self.x = x
        self.y = y
    
    def to_tuple(self) -> Tuple[int, int]:
        """Convert to tuple for pygame functions"""
        return (self.x, self.y)
    
    def to_rect(self) -> Rect:
        """Convert to pygame.Rect for collision detection"""
        return Rect(
            self.x * GameConfig.GRID_SIZE,
            self.y * GameConfig.GRID_SIZE,
            GameConfig.GRID_SIZE,
            GameConfig.GRID_SIZE
        )
    
    def __add__(self, other: 'Position') -> 'Position':
        return Position(self.x + other.x, self.y + other.y)
    
    def __eq__(self, other: Any) -> bool:
        if not isinstance(other, Position):
            return False
        return self.x == other.x and self.y == other.y
        
    def __hash__(self) -> int:
        return hash((self.x, self.y))


class Snake:
    """Represents the snake in the game"""
    
    def __init__(self, start_pos: Position = None):
        start_pos = start_pos or Position(GameConfig.GRID_COUNT // 2, 
                                        GameConfig.GRID_COUNT // 2)
        self.positions: List[Position] = [start_pos]
        self.direction: Direction = Direction.RIGHT
        self.next_direction: Direction = Direction.RIGHT
        self.grow: bool = False
        self.alive: bool = True
    
    def get_head_position(self) -> Position:
        return self.positions[0]
        
    def get_head_tuple(self) -> Tuple[int, int]:
        return self.positions[0].to_tuple()
    
    def update(self) -> bool:
        """Update snake position and check for collisions"""
        if not self.alive:
            return False
            
        # Update direction
        self.direction = self.next_direction
        
        # Calculate new head position with wrap-around
        head = self.get_head_position()
        dir_vec = Position(*self.direction.value)
        new_head = head + dir_vec
        
        # Wrap around screen edges
        new_head.x %= GameConfig.GRID_COUNT
        new_head.y %= GameConfig.GRID_COUNT
        
        # Check for self collision
        if any(pos == new_head for pos in self.positions[1:]):
            self.alive = False
            return False
        
        # Add new head
        self.positions.insert(0, new_head)
        
        # Remove tail if not growing
        if not self.grow:
            self.positions.pop()
        else:
            self.grow = False
            
        return True
    
    def change_direction(self, new_direction: Direction) -> None:
        """Change snake direction if not making a 180-degree turn"""
        if not Direction.is_opposite(self.direction, new_direction):
            self.next_direction = new_direction
    
    def grow_snake(self) -> None:
        """Mark the snake to grow in the next update"""
        self.grow = True
    
    def get_score(self) -> int:
        """Calculate score based on snake length"""
        return len(self.positions) - 1  # Subtract initial length
        
    def reset(self, start_pos: Position = None) -> None:
        """Reset snake to initial state"""
        start_pos = start_pos or Position(GameConfig.GRID_COUNT // 2, 
                                        GameConfig.GRID_COUNT // 2)
        self.positions = [start_pos]
        self.direction = Direction.RIGHT
        self.next_direction = Direction.RIGHT
        self.grow = False
        self.alive = True

class Food:
    """Represents the food that the snake can eat"""
    
    def __init__(self, snake_positions: List[Position]):
        self.position: Position = Position(0, 0)
        self.randomize_position(snake_positions)
    
    def randomize_position(self, snake_positions: List[Position]) -> None:
        """Find a random position not occupied by the snake"""
        while True:
            self.position = Position(
                random.randint(0, GameConfig.GRID_COUNT - 1),
                random.randint(0, GameConfig.GRID_COUNT - 1)
            )
            if self.position not in snake_positions:
                break
                
    def get_position_tuple(self) -> Tuple[int, int]:
        """Get position as a tuple for drawing"""
        return self.position.to_tuple()
    
    def check_collision(self, position: Position) -> bool:
        """Check if given position collides with food"""
        return self.position == position

class Game:
    """Main game class managing the game loop and state"""
    
    def __init__(self):
        # Initialize Pygame and get screen surface
        self.screen, self.clock = init_pygame()
        
        # Pre-render text surfaces for better performance
        self.font = pg.font.SysFont('Arial', 24, bold=True)
        self._init_text_surfaces()
        
        # Game state
        self.reset_game()
        
        # Input handling with key bindings
        self.key_bindings = {
            pg.K_UP: Direction.UP,
            pg.K_DOWN: Direction.DOWN,
            pg.K_LEFT: Direction.LEFT,
            pg.K_RIGHT: Direction.RIGHT,
            pg.K_ESCAPE: 'QUIT',
            pg.K_r: 'RESTART',
            pg.K_p: 'PAUSE'
        }
        
        # Game flags
        self.paused = False
        
    def _init_text_surfaces(self) -> None:
        """Pre-render static text surfaces"""
        # Score text is dynamic, but we can prepare the label
        self.score_label = self.font.render('Score: ', True, GameConfig.Colors.WHITE)
        
        # Game over text
        self.game_over_text = self.font.render(
            'GAME OVER - Press R to Restart',
            True,
            GameConfig.Colors.WHITE
        )
        self.game_over_rect = self.game_over_text.get_rect(
            center=(GameConfig.WINDOW_SIZE//2, GameConfig.WINDOW_SIZE//2)
        )
        
        # Pause text
        self.pause_text = self.font.render(
            'PAUSED - Press P to Continue',
            True,
            GameConfig.Colors.WHITE
        )
        self.pause_rect = self.pause_text.get_rect(
            center=(GameConfig.WINDOW_SIZE//2, GameConfig.WINDOW_SIZE//2 - 50)
        )
    
    def reset_game(self):
        self.snake = Snake()
        self.food = Food(self.snake.positions)
        self.game_over = False
        self.score = 0
    
    def handle_events(self) -> bool:
        """Process all events and return False if the game should quit"""
        for event in pg.event.get():
            if event.type == pg.QUIT:
                return False
                
            if event.type == pg.KEYDOWN:
                # Handle restart regardless of game state
                if event.key == pg.K_r:  # RESTART
                    self.reset_game()
                    continue
                    
                # Toggle pause if not game over
                if event.key == pg.K_p and not self.game_over:  # PAUSE
                    self.paused = not self.paused
                    continue
                    
                # Handle quit
                if event.key == pg.K_ESCAPE:  # QUIT
                    return False
                    
                # Only process direction changes if game is running (not paused, not over)
                if not self.game_over and not self.paused:
                    direction = self.key_bindings.get(event.key)
                    if isinstance(direction, Direction):
                        self.snake.change_direction(direction)
                
                # Handle window close with Alt+F4
                if event.key == pg.K_F4 and (event.mod & pg.KMOD_ALT):
                    return False
        
        return True
    
    def update(self) -> None:
        """Update game state"""
        if self.game_over or self.paused:
            return
            
        # Update snake position
        if not self.snake.update():
            self.game_over = True
            self.high_score = max(self.score, getattr(self, 'high_score', 0))
            return
            
        # Check for food collision using rect collision for accuracy
        head_rect = self.snake.get_head_position().to_rect()
        food_rect = self.food.position.to_rect()
        
        if head_rect.colliderect(food_rect):
            self.snake.grow_snake()
            self.food.randomize_position(self.snake.positions)
            self.score = self.snake.get_score()
            
            # Optional: Play sound effect here if audio is added
            # if hasattr(self, 'eat_sound'):
            #     self.eat_sound.play()
    
    def draw(self) -> None:
        """Render the game state"""
        self.screen.fill(GameConfig.Colors.BLACK)
        
        self._draw_grid()
        self._draw_snake()
        self._draw_food()
        self._draw_ui()
        
        pygame.display.flip()
    
    def _draw_grid(self) -> None:
        """Draw the game grid"""
        for x in range(0, GameConfig.WINDOW_SIZE, GameConfig.GRID_SIZE):
            for y in range(0, GameConfig.WINDOW_SIZE, GameConfig.GRID_SIZE):
                rect = Rect(x, y, GameConfig.GRID_SIZE, GameConfig.GRID_SIZE)
                pg_draw.rect(self.screen, GameConfig.Colors.GRID, rect, 1)
    
    def _draw_snake(self) -> None:
        """Draw the snake on the screen"""
        for i, pos in enumerate(self.snake.positions):
            rect = Rect(
                pos.x * GameConfig.GRID_SIZE,
                pos.y * GameConfig.GRID_SIZE,
                GameConfig.GRID_SIZE,
                GameConfig.GRID_SIZE
            )
            # Head is a different color
            color = GameConfig.Colors.DARK_GREEN if i > 0 else GameConfig.Colors.GREEN
            pg_draw.rect(self.screen, color, rect)
            pg_draw.rect(self.screen, GameConfig.Colors.SNAKE_BORDER, rect, 1)
    
    def _draw_food(self) -> None:
        """Draw the food on the screen"""
        food_rect = Rect(
            self.food.position.x * GameConfig.GRID_SIZE,
            self.food.position.y * GameConfig.GRID_SIZE,
            GameConfig.GRID_SIZE,
            GameConfig.GRID_SIZE
        )
        pg_draw.rect(self.screen, GameConfig.Colors.RED, food_rect)
    
    def _draw_ui(self) -> None:
        """Draw the user interface elements"""
        # Draw score (using pre-rendered label and dynamic value)
        score_value = self.font.render(str(self.score), True, GameConfig.Colors.WHITE)
        self.screen.blit(self.score_label, (10, 10))
        self.screen.blit(score_value, (self.score_label.get_width() + 10, 10))
        
        # Draw game over message if game is over
        if self.game_over:
            # Semi-transparent overlay
            overlay = Surface((GameConfig.WINDOW_SIZE, GameConfig.WINDOW_SIZE), pg.SRCALPHA)
            overlay.fill((0, 0, 0, 180))  # Semi-transparent black
            self.screen.blit(overlay, (0, 0))
            
            # Draw game over text
            self.screen.blit(self.game_over_text, self.game_over_rect)
            
            # Add high score if implemented
            high_score_text = self.font.render(
                f'High Score: {self.high_score}',
                True,
                GameConfig.Colors.WHITE
            )
            high_score_rect = high_score_text.get_rect(
                center=(GameConfig.WINDOW_SIZE//2, GameConfig.WINDOW_SIZE//2 + 40)
            )
            self.screen.blit(high_score_text, high_score_rect)
        
        # Draw pause message if game is paused
        elif self.paused:
            # Semi-transparent overlay
            overlay = Surface((GameConfig.WINDOW_SIZE, GameConfig.WINDOW_SIZE), pg.SRCALPHA)
            overlay.fill((0, 0, 0, 128))  # Semi-transparent black
            self.screen.blit(overlay, (0, 0))
            
            # Draw pause text
            self.screen.blit(self.pause_text, self.pause_rect)
    
    def get_current_fps(self) -> int:
        """Calculate current FPS based on snake length"""
        # Increase FPS as snake grows, but cap at MAX_FPS
        length_bonus = min(len(self.snake.positions) // 3, 20)  # Add 1 FPS per 3 segments, max +20
        return min(GameConfig.BASE_FPS + length_bonus, GameConfig.MAX_FPS)
    
    def run(self):
        """Main game loop"""
        running = True
        while running:
            running = self.handle_events()
            self.update()
            self.draw()
            # Use dynamic FPS based on snake length
            self.clock.tick(self.get_current_fps())

def main() -> None:
    """Entry point for the game with proper initialization and cleanup"""
    # Set up the environment
    os.environ['SDL_VIDEO_CENTERED'] = '1'  # Try to center the window
    
    try:
        # Initialize the game (which initializes Pygame)
        game = Game()
        
        # Now that Pygame is initialized, we can modify display settings
        pg.mouse.set_visible(False)
        
        # Run the game
        game.run()
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"An error occurred: {e}")
    finally:
        # Clean up Pygame
        if 'pg' in globals():
            pg.quit()
        sys.exit()

if __name__ == "__main__":
    # Add a small delay to allow the console to initialize
    import time
    time.sleep(0.1)
    main()