"""
Mode partícules: un núvol 3D de rodones difuminades que ondula
endavant i endarrere com una sola tela, amb un color que va canviant molt a poc a poc.

Claus perquè sigui lleuger:
- Les rodones es pre-renderitzen en gris (mides × intensitats × posicions de mig píxel)
  i es dibuixen amb suma de llum (BLEND_RGB_ADD): on se n'encavalquen moltes, brilla més.
- Les posicions de totes les partícules es calculen alhora amb numpy.
- El color s'aplica un sol cop per fotograma a tota la capa (multiplicació), així no cal
  tornar a pintar cap sprite quan el to canvia.
"""
import colorsys
import math
import time
import numpy as np
import pygame
from renderers.base_renderer import BaseRenderer

INTENSITY_LEVELS = 16      # nivells de brillantor pre-renderitzats per a cada mida
SPRITE_PEAK = 170          # valor de gris al centre d'una rodona sola a brillantor màxima
HIGHLIGHT_FROM = 150       # a partir d'aquest gris (encavalcaments) el color tira cap a blanc


class ParticleRenderer(BaseRenderer):
    """Núvol de partícules que s'apropen i s'allunyen en una onada comuna."""

    def __init__(self, width: int = 800, height: int = 600, fullscreen: bool = False, n_particles: int = 650) -> None:
        super().__init__(width, height, trail_alpha=255, fullscreen=fullscreen)
        rng = np.random.default_rng(11)

        # --- Núvol base: el·lipsoide aplanat, més dens al centre ---
        p = rng.normal(size=(n_particles, 3)) * np.array([0.95, 0.55, 0.30])
        self.base = np.clip(p, [-2.4, -1.5, -0.9], [2.4, 1.5, 0.9]).astype(np.float32)
        self.size_factor = rng.uniform(0.6, 1.4, n_particles).astype(np.float32)
        self.bright_factor = rng.uniform(0.45, 1.0, n_particles).astype(np.float32)
        # Fase de l'ondulació segons la posició: les veïnes es mouen gairebé igual (textura)
        self.wave_phase = (1.3 * self.base[:, 0] + 0.9 * self.base[:, 1]).astype(np.float32)
        self.wave_phase2 = (-0.8 * self.base[:, 0] + 1.4 * self.base[:, 1]).astype(np.float32)

        # --- Càmera ---
        self.cam_dist = 4.0
        self.focal = height * 1.1
        self.base_diameter = height * 0.022

        # --- Sprites pre-renderitzats ---
        self.max_d = int(self.base_diameter * 1.4 * 2.2) + 2
        self.sprites = self._build_sprites(self.max_d)

        # --- Capes (es reutilitzen cada fotograma) ---
        self.layer = pygame.Surface((width, height)).convert()       # partícules en gris
        self.colored = pygame.Surface((width, height)).convert()     # capa tenyida
        self.highlight = pygame.Surface((width, height)).convert()   # excés de llum -> blanc
        # Superfícies de color sòlid: fer MULT/SUB amb blit() és ~20x més ràpid que amb fill()
        self.tint = pygame.Surface((width, height)).convert()
        self.tint_color = None
        self.threshold = pygame.Surface((width, height)).convert()
        self.threshold.fill((HIGHLIGHT_FROM,) * 3)
        self.set_background(self._build_starfield(rng))

        # --- Estat suavitzat (tot lent, perquè sigui relaxant) ---
        self.start_time = time.perf_counter()
        self.last_time = None
        self.bass_slow = 0.0
        self.flash = 0.0
        self.spec_slow = None

    # ---------- Preparació (un sol cop) ----------

    def _build_sprites(self, max_d: int) -> dict:
        """Rodones difuminades en gris: sprites[(diàmetre, nivell, fx, fy)].

        fx, fy (0 o 1) desplacen la rodona mig píxel, perquè el moviment lent sigui suau.
        """
        sprites = {}
        for d in range(2, max_d + 1):
            size = d + 4                                  # marge per a la vora suau i la resplendor
            R = d / 2.0
            for fx in (0, 1):
                for fy in (0, 1):
                    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) + 0.5
                    cx, cy = size / 2 + 0.5 * fx, size / 2 + 0.5 * fy
                    r = np.sqrt((xx - cx) ** 2 + (yy - cy) ** 2)
                    disc = np.clip((R - r) / 1.2 + 0.5, 0.0, 1.0)            # disc de vora suau
                    glow = np.exp(-((r / max(R, 0.8)) ** 2) * 1.6)          # nucli una mica més brillant
                    profile = 0.6 * disc + 0.4 * glow
                    for lvl in range(1, INTENSITY_LEVELS + 1):
                        gray = np.clip(profile * (lvl / INTENSITY_LEVELS) * SPRITE_PEAK + 0.5, 0, 255).astype(np.uint8)
                        rgb = np.repeat(gray.T[:, :, None], 3, axis=2)       # surfarray espera (x, y)
                        sprites[(d, lvl, fx, fy)] = pygame.surfarray.make_surface(rgb).convert()
        return sprites

    def _build_starfield(self, rng: np.random.Generator) -> pygame.Surface:
        """Fons gairebé negre amb estrelles diminutes i quietes."""
        bg = pygame.Surface((self.width, self.height)).convert()
        bg.fill((4, 4, 10))
        n = int(self.width * self.height / 1800)
        for x, y, v in zip(rng.integers(0, self.width, n), rng.integers(0, self.height, n), rng.uniform(18, 70, n)):
            bg.set_at((int(x), int(y)), (int(v), int(v), int(v * 1.15)))
        return bg

    # ---------- Fotograma ----------

    def render(self, bass: float, mid: float, treble: float, beat: bool, spectrum=None) -> None:
        now = time.perf_counter()
        t = now - self.start_time
        dt = 1 / 60 if self.last_time is None else min(now - self.last_time, 0.1)
        self.last_time = now

        # Reacció a la música, molt suavitzada
        self.bass_slow += (bass - self.bass_slow) * (1 - math.exp(-dt / 1.5))
        if beat:
            self.flash = 1.0
        self.flash *= math.exp(-dt / 0.5)
        if spectrum is not None:
            spec = np.asarray(spectrum, dtype=np.float32)
            if self.spec_slow is None or len(self.spec_slow) != len(spec):
                self.spec_slow = spec.copy()
            self.spec_slow += (spec - self.spec_slow) * (1 - math.exp(-dt / 0.3))

        # 1. Ondulació en profunditat (anada i tornada), més ampla com més greus
        amp = 0.55 * (0.55 + 0.9 * self.bass_slow)
        w1, w2 = 2 * math.pi * t / 9.0, 2 * math.pi * t / 14.0
        dz = amp * (0.7 * np.sin(w1 + self.wave_phase) + 0.3 * np.sin(w2 + self.wave_phase2))
        x, y, z = self.base[:, 0], self.base[:, 1], self.base[:, 2] + dz

        # 2. Balanceig lent del núvol sencer perquè es noti el volum
        a = 0.35 * math.sin(2 * math.pi * t / 70.0)     # gir al voltant de l'eix vertical
        b = 0.15 * math.sin(2 * math.pi * t / 53.0)     # inclinació al voltant de l'eix horitzontal
        x, z = x * math.cos(a) + z * math.sin(a), -x * math.sin(a) + z * math.cos(a)
        y, z = y * math.cos(b) - z * math.sin(b), y * math.sin(b) + z * math.cos(b)

        # 3. Perspectiva: el que s'apropa es fa més gran i més brillant
        depth = self.cam_dist + z
        near = self.cam_dist / depth
        sx = self.width / 2 + self.focal * x / depth
        sy = self.height / 2 + self.focal * y / depth
        diam = np.clip(self.base_diameter * self.size_factor * near * (1 + 0.1 * self.bass_slow), 2, self.max_d)
        bright = self.bright_factor * near ** 2 * 0.8 * (1 + 0.35 * self.flash)
        if self.spec_slow is not None:
            # Cada partícula escolta la freqüència de la seva posició horitzontal
            band = np.clip(sx / self.width, 0, 1) * (len(self.spec_slow) - 1)
            bright = bright * (0.55 + 0.9 * np.interp(band, np.arange(len(self.spec_slow)), self.spec_slow))
        level = np.clip(np.rint(bright * INTENSITY_LEVELS), 0, INTENSITY_LEVELS).astype(int)

        # 4. Posició en mitjos píxels per triar la versió desplaçada del sprite
        d_int = np.rint(diam).astype(int)
        size = d_int + 4
        qx = np.rint((sx - size / 2) * 2).astype(int)
        qy = np.rint((sy - size / 2) * 2).astype(int)
        visible = (level > 0) & (qx > -2 * size) & (qx < 2 * self.width) & (qy > -2 * size) & (qy < 2 * self.height)

        self.layer.fill((0, 0, 0))
        add = pygame.BLEND_RGB_ADD
        sprites = self.sprites
        self.layer.blits(
            [(sprites[(d, l, x2 & 1, y2 & 1)], (x2 >> 1, y2 >> 1), None, add)
             for d, l, x2, y2 in zip(d_int[visible].tolist(), level[visible].tolist(),
                                     qx[visible].tolist(), qy[visible].tolist())],
            doreturn=False,
        )

        # 5. Color: to que gira molt a poc a poc (un cicle cada 2,5 minuts)
        hue = (0.68 + t / 150.0) % 1.0
        r, g, b2 = colorsys.hsv_to_rgb(hue, 0.6, 1.0)
        tint_color = (int(r * 255), int(g * 255), int(b2 * 255))
        if tint_color != self.tint_color:          # el to canvia tan a poc a poc que no cal cada fotograma
            self.tint.fill(tint_color)
            self.tint_color = tint_color
        self.colored.blit(self.layer, (0, 0))
        self.colored.blit(self.tint, (0, 0), special_flags=pygame.BLEND_RGB_MULT)
        # On s'encavalquen moltes rodones, el color s'aclareix cap al blanc
        self.highlight.blit(self.layer, (0, 0))
        self.highlight.blit(self.threshold, (0, 0), special_flags=pygame.BLEND_RGB_SUB)

        self.canvas.blit(self.background, (0, 0))
        self.canvas.blit(self.colored, (0, 0), special_flags=add)
        self.canvas.blit(self.highlight, (0, 0), special_flags=add)

        self.screen.blit(self.canvas, (0, 0))
        pygame.display.flip()
        self.clock.tick(60)
