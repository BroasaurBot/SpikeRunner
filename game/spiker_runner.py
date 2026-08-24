"""Three-lane endless runner controlled by keyboard or eye-gesture commands."""

from __future__ import annotations

import argparse
import queue
import random
import socket
import threading
from pathlib import Path

import pygame

SCREEN_WIDTH = 600
SCREEN_HEIGHT = 850
CENTER = SCREEN_WIDTH // 2
LANE_WIDTH = 150
VALID_COMMANDS = frozenset("NLRB")

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
IMAGE_DIRECTORY = REPOSITORY_ROOT / "assets" / "images"
AUDIO_DIRECTORY = REPOSITORY_ROOT / "assets" / "audio"


def parse_controller_commands(payload: bytes | str) -> list[str]:
    """Extract valid one-character commands from a TCP payload."""
    text = payload.decode("ascii", errors="ignore") if isinstance(payload, bytes) else payload
    return [character for character in text.upper() if character in VALID_COMMANDS]


class SilentSound:
    """Fallback used when an audio device is unavailable."""

    def play(self) -> None:
        return None


class Player(pygame.sprite.Sprite):
    def __init__(self, image: pygame.Surface) -> None:
        super().__init__()
        self.image = pygame.transform.scale(image, (130, 130))
        self.rect = self.image.get_rect(width=100, height=100)
        self.pos = 0
        self.reset()

    def move(self, direction: str) -> None:
        if direction == "LEFT" and self.pos > -1:
            self.pos -= 1
        elif direction == "RIGHT" and self.pos < 1:
            self.pos += 1
        self.rect.centerx = CENTER + self.pos * LANE_WIDTH

    def reset(self) -> None:
        self.pos = 0
        self.rect.center = (CENTER, 750)


class Obstacle(pygame.sprite.Sprite):
    def __init__(self, image: pygame.Surface, start_x: int, speed: int) -> None:
        super().__init__()
        size = random.randint(40, 110)
        self.image = pygame.transform.scale(image, (size, size))
        self.rect = self.image.get_rect(center=(start_x, 0))
        self.speed = speed

    def update(self) -> None:
        self.rect.y += self.speed
        if self.rect.y > SCREEN_HEIGHT:
            self.kill()


class Laser(pygame.sprite.Sprite):
    def __init__(self, image: pygame.Surface, start_x: int, start_y: int, speed: int) -> None:
        super().__init__()
        transformed = pygame.transform.scale(image, (80, 50))
        self.image = pygame.transform.rotate(transformed, -90)
        self.rect = self.image.get_rect(center=(start_x, start_y))
        self.speed = speed

    def update(self) -> None:
        self.rect.y -= self.speed
        if self.rect.bottom < 0:
            self.kill()


class Explosion(pygame.sprite.Sprite):
    def __init__(self, image: pygame.Surface, start_x: int, start_y: int) -> None:
        super().__init__()
        self.original = pygame.transform.scale(image, (50, 50))
        self.image = self.original
        self.rect = self.image.get_rect(center=(start_x, start_y))
        self.frame = 0
        self.frame_duration = 20

    def update(self) -> None:
        self.frame += 1
        if self.frame >= self.frame_duration:
            self.kill()
            return
        size = int(50 + (self.frame / self.frame_duration) * 50)
        centre = self.rect.center
        self.image = pygame.transform.scale(self.original, (size, size))
        self.rect = self.image.get_rect(center=centre)


def load_assets(audio_available: bool = True) -> dict[str, object]:
    """Load repository-relative game assets."""
    required = {
        "ship": IMAGE_DIRECTORY / "ship.png",
        "asteroid": IMAGE_DIRECTORY / "asteroid.png",
        "laser": IMAGE_DIRECTORY / "laser.png",
        "explosion": IMAGE_DIRECTORY / "explosion.png",
        "background": IMAGE_DIRECTORY / "background.jpeg",
        "music": AUDIO_DIRECTORY / "bgmusic.mp3",
        "laser_sound": AUDIO_DIRECTORY / "laser.wav",
        "explosion_sound": AUDIO_DIRECTORY / "explosion.wav",
    }
    missing = [str(path) for path in required.values() if not path.is_file()]
    if missing:
        raise FileNotFoundError("Missing game assets:\n" + "\n".join(missing))

    laser_sound: pygame.mixer.Sound | SilentSound = SilentSound()
    explosion_sound: pygame.mixer.Sound | SilentSound = SilentSound()
    if audio_available:
        laser_sound = pygame.mixer.Sound(required["laser_sound"])
        explosion_sound = pygame.mixer.Sound(required["explosion_sound"])
        laser_sound.set_volume(0.5)
        explosion_sound.set_volume(0.5)

    return {
        "ship": pygame.image.load(required["ship"]).convert_alpha(),
        "asteroid": pygame.image.load(required["asteroid"]).convert_alpha(),
        "laser": pygame.image.load(required["laser"]).convert_alpha(),
        "explosion": pygame.image.load(required["explosion"]).convert_alpha(),
        "background": pygame.image.load(required["background"]).convert(),
        "music": required["music"],
        "laser_sound": laser_sound,
        "explosion_sound": explosion_sound,
    }


class Game:
    def __init__(self, *, keyboard_only: bool, host: str, port: int) -> None:
        pygame.mixer.pre_init()
        pygame.init()
        self.audio_available = pygame.mixer.get_init() is not None
        self.screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT))
        pygame.display.set_caption("Spiker Runner")
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("Arial", 24)
        self.assets = load_assets(self.audio_available)

        self.keyboard_only = keyboard_only
        self.host = host
        self.port = port
        self.command_queue: queue.SimpleQueue[str] = queue.SimpleQueue()
        self.stop_event = threading.Event()
        self.server_socket: socket.socket | None = None
        self.controller_connected = False
        self.last_command = "N"

        self.player = Player(self.assets["ship"])
        self.obstacles = pygame.sprite.Group()
        self.lasers = pygame.sprite.Group()
        self.explosions = pygame.sprite.Group()
        self.settings = {"speed": 1, "hardness": 0, "laser_speed": 20}
        self.score = 0
        self.tick = 0
        self.game_index = 0
        self.index_width = 180
        self.free_pos = 0
        self.no_spawn = 2
        self.running = False

        if self.audio_available:
            pygame.mixer.music.load(self.assets["music"])
            pygame.mixer.music.set_volume(0.3)
            pygame.mixer.music.play(-1)
        if not keyboard_only:
            self._start_controller_server()

    def _start_controller_server(self) -> None:
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(1)
        self.server_socket.settimeout(0.5)
        thread = threading.Thread(target=self._controller_server, daemon=True)
        thread.start()

    def _controller_server(self) -> None:
        assert self.server_socket is not None
        while not self.stop_event.is_set():
            try:
                client, _ = self.server_socket.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            self.controller_connected = True
            with client:
                client.settimeout(0.5)
                while not self.stop_event.is_set():
                    try:
                        payload = client.recv(1024)
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    if not payload:
                        break
                    for command in parse_controller_commands(payload):
                        self.command_queue.put(command)
            self.controller_connected = False
            self.last_command = "N"

    def _fire(self) -> None:
        self.lasers.add(
            Laser(
                self.assets["laser"],
                self.player.rect.centerx + 5,
                self.player.rect.top,
                self.settings["laser_speed"],
            )
        )
        self.assets["laser_sound"].play()

    def _process_controller_commands(self) -> None:
        while not self.command_queue.empty():
            command = self.command_queue.get()
            if command == "N":
                self.last_command = "N"
                continue
            if command == self.last_command:
                continue
            if command == "L":
                self.player.move("LEFT")
            elif command == "R":
                self.player.move("RIGHT")
            elif command == "B":
                self._fire()
            self.last_command = command

    def _start_screen(self) -> bool:
        while True:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_s:
                        return True
                    if event.key == pygame.K_q:
                        return False

            self.screen.fill((0, 0, 0))
            title = self.font.render("Spiker Runner", True, (255, 255, 255))
            if self.keyboard_only:
                status_text = "Keyboard-only mode"
                status_colour = (255, 255, 255)
            elif self.controller_connected:
                status_text = "Controller connected"
                status_colour = (0, 255, 0)
            else:
                status_text = f"Waiting on {self.host}:{self.port}"
                status_colour = (255, 80, 80)
            self.screen.blit(title, (CENTER - 70, 250))
            self.screen.blit(self.font.render(status_text, True, status_colour), (CENTER - 120, 300))
            self.screen.blit(self.font.render("Press S to start", True, (255, 255, 255)), (CENTER - 80, 400))
            self.screen.blit(self.font.render("Press Q to quit", True, (255, 255, 255)), (CENTER - 80, 450))
            pygame.display.flip()
            self.clock.tick(15)

    def _events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self.running = False
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_LEFT:
                    self.player.move("LEFT")
                elif event.key == pygame.K_RIGHT:
                    self.player.move("RIGHT")
                elif event.key in (pygame.K_UP, pygame.K_SPACE):
                    self._fire()

    def _update(self) -> None:
        self._process_controller_commands()
        if self.score and self.score % 80 == 0:
            self.settings["speed"] = min(10, self.settings["speed"] + 1)
        if self.score and self.score % 40 == 0:
            self.settings["hardness"] = min(40, self.settings["hardness"] + 1)
            self.score += 1

        if self.game_index > self.index_width:
            if random.randint(0, 100) < 30 + 2 * self.settings["hardness"]:
                direction = random.randint(0, 1) * 2 - 1
                self.no_spawn = self.free_pos
                self.free_pos = min(1, max(-1, self.free_pos + direction))

            for lane in (-1, 0, 1):
                if lane not in (self.free_pos, self.no_spawn):
                    if random.randint(0, 100) < 20 + 2 * self.settings["hardness"]:
                        self.obstacles.add(
                            Obstacle(
                                self.assets["asteroid"],
                                CENTER + lane * LANE_WIDTH,
                                self.settings["speed"],
                            )
                        )
            self.no_spawn = 2
            self.game_index = 0

        self.obstacles.update()
        self.lasers.update()
        self.explosions.update()
        self.game_index += self.settings["speed"]

        if pygame.sprite.spritecollideany(self.player, self.obstacles):
            self.running = False

        collisions = pygame.sprite.groupcollide(self.lasers, self.obstacles, True, True)
        for laser in collisions:
            self.explosions.add(
                Explosion(self.assets["explosion"], laser.rect.centerx, laser.rect.top)
            )
            self.assets["explosion_sound"].play()

        if self.tick % 10 == 0:
            self.score += 1
        self.tick += 1

    def _draw(self) -> None:
        self.screen.blit(self.assets["background"], (0, -220))
        self.screen.blit(self.player.image, self.player.rect)
        self.obstacles.draw(self.screen)
        self.lasers.draw(self.screen)
        self.explosions.draw(self.screen)
        self.screen.blit(
            self.font.render(f"Score: {int(self.score)}", True, (255, 255, 255)),
            (10, 10),
        )
        pygame.display.flip()

    def _game_over(self) -> bool:
        while True:
            self.screen.fill((0, 0, 0))
            self.screen.blit(
                self.font.render(f"Game over — score: {int(self.score)}", True, (255, 255, 255)),
                (CENTER - 140, 300),
            )
            self.screen.blit(
                self.font.render("Press R to retry or Q to quit", True, (255, 255, 255)),
                (CENTER - 160, 400),
            )
            pygame.display.flip()
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    return False
                if event.type == pygame.KEYDOWN:
                    if event.key == pygame.K_r:
                        return True
                    if event.key == pygame.K_q:
                        return False
            self.clock.tick(15)

    def _reset(self) -> None:
        self.obstacles.empty()
        self.lasers.empty()
        self.explosions.empty()
        self.player.reset()
        self.settings = {"speed": 1, "hardness": 0, "laser_speed": 20}
        self.score = 0
        self.tick = 0
        self.game_index = 0
        self.free_pos = 0
        self.no_spawn = 2
        self.running = True

    def run(self) -> None:
        try:
            if not self._start_screen():
                return
            play_again = True
            while play_again:
                self._reset()
                while self.running:
                    self._events()
                    self._update()
                    self._draw()
                    self.clock.tick(60)
                play_again = self._game_over()
        finally:
            self.shutdown()

    def shutdown(self) -> None:
        self.stop_event.set()
        if self.server_socket is not None:
            self.server_socket.close()
        pygame.quit()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--keyboard-only", action="store_true", help="Do not open the TCP controller server")
    parser.add_argument("--host", default="localhost", help="Controller server host")
    parser.add_argument("--port", type=int, default=8888, help="Controller server port")
    return parser


def main() -> None:
    arguments = build_parser().parse_args()
    Game(keyboard_only=arguments.keyboard_only, host=arguments.host, port=arguments.port).run()


if __name__ == "__main__":
    main()

