import pygame
import colorsys
import math
import random
import numpy as np
from renderers.base_renderer import BaseRenderer
from renderers.circle.halo import Halo

class VisualizerRenderer(BaseRenderer):
    """Mode cercle: cercle central, barres radials i halos sincronitzats amb els beats."""

    def __init__(self, width: int = 800, height: int = 600, fullscreen: bool = False) -> None:
        super().__init__(width, height, trail_alpha=40, fullscreen=fullscreen)
        self.pulse = 0.0
        self.halos = []
        self.max_age = 60.0
        self.rotation_angle = 0.0
        self.hue_shift = 0.0

        # Barres d'espectre de sota: tantes com càpiguen (una cada ~13 px)
        self.n_bars = max(16, self.width // 13)
        self.bar_max_h = int(self.height * 0.2)
        self.peaks = np.zeros(self.n_bars)        # marques de pic que cauen a poc a poc
        self.peak_fall = 0.006                    # quant cau la marca per fotograma (fracció de l'alçada màxima)

    def _band_to_color(self, hue: float, value: float, saturation: float = 1.0) -> tuple[int, int, int]:
        """Converteix un to (hue), saturació i lluminositat (value) en un color RGB per a pygame."""
        r, g, b = colorsys.hsv_to_rgb(hue, saturation, value)
        return int(r * 255), int(g * 255), int(b * 255)

    def render(self, bass: float, mid: float, treble: float, beat: bool, spectrum=None) -> None:
        """Dibuixa un fotograma complet: cercle, barres radials, halos i un pols de color sincronitzat amb els beats."""
        self.fade_trail()    # Esvaeix el rastre del fotograma anterior

        # 1. Cercle central reactiu als greus i mitjans
        center_x, center_y = self.width // 2, self.height // 2
        radius = 50 + bass * 100  # Amplifica l'efecte visual dels greus
        value = min(1.0, 0.4 + mid * 0.6)
        base_color = self._band_to_color(treble, value)
        r_int, g_int, b_int = self._apply_pulse(base_color, self.pulse)
        pygame.draw.circle(
            self.canvas, (r_int, g_int, b_int), (center_x, center_y), int(radius)
        )

        # 2. Barres radials (Graves, Mitjans, Aguts)
        N = 9  # Nombre de copies simètriques
        values = [bass, mid, treble]
        self.rotation_angle = (self.rotation_angle + 0.2) % 360 # Incrementa l'angle de rotació per a l'animació
        self.hue_shift = (self.hue_shift + 0.001) % 1.0  # Incrementa el desplaçament de to per a l'animació

        for i in range(N):
            band_index = i % 3 # cicle entre greus/mitjans/aguts
            val = values[band_index]
            hue = (band_index / 3.0 + self.hue_shift) % 1.0  # Desplaçament de to per a l'animació 

            base_color = self._band_to_color(hue, min(1.0, 0.4 + val * 0.6))
            color = self._apply_pulse(base_color, self.pulse)

            angle = math.radians(i * (360.0 / N)+ self.rotation_angle)
            self._draw_radial_bar(angle_rad=angle, length=val * 200, color=color, inner_radius=20, thickness=5)

        # 2b. Espectre a la part de sota (greus a l'esquerra, aguts a la dreta)
        if spectrum is not None:
            self._draw_spectrum_bars(spectrum)

        # 3. Halos visuals que apareixen amb els beats
        for halo in self.halos:
            halo.update()
            color = halo.get_color(self.bg_color)
            pygame.draw.circle(self.canvas, color, (center_x, center_y), int(halo.radius), width=2)

        self.halos = [h for h in self.halos if h.is_alive()]

        if beat:
            self.pulse = min(1.0, self.pulse + 0.5)
            hue = random.random()  # qualsevol valor entre 0.0 i 1.0 → qualsevol color del cercle cromàtic
            color = self._band_to_color(hue, 1.0)  # value=1.0 perquè neixi ben lluminós
            self.halos.append(Halo(radius=radius, base_color=color, max_age=self.max_age))  # afegim un nou halo amb el color del beat
        else:
            self.pulse *= 0.95

        self.screen.blit(self.canvas, (0, 0))
        pygame.display.flip()
        self.clock.tick(60)

    def _draw_spectrum_bars(self, spectrum: np.ndarray) -> None:
        """Dibuixa l'espectre com a barres verticals, cadascuna amb la seva franja de freqüències."""
        # Reajustem l'espectre de l'analitzador al nombre de barres que hi caben
        src = np.linspace(0.0, 1.0, len(spectrum))
        dst = np.linspace(0.0, 1.0, self.n_bars)
        levels = np.interp(dst, src, spectrum)
        self.peaks = np.maximum(levels, self.peaks - self.peak_fall)

        slot = self.width / self.n_bars
        bar_w = max(2, int(slot * 0.7))
        for i in range(self.n_bars):
            x = int(i * slot + (slot - bar_w) / 2)
            frac = i / (self.n_bars - 1)
            # Mateix cercle cromàtic que les barres radials: to dels greus -> to dels aguts
            hue = (frac * 2.0 / 3.0 + self.hue_shift) % 1.0
            val = float(levels[i])
            # Les barres de sota es mantenen més vives entre beats (floor 0.65)
            color = self._apply_pulse(self._band_to_color(hue, min(1.0, 0.5 + val * 0.5)), self.pulse, floor=0.65)
            h = int(val * self.bar_max_h)
            if h > 0:
                pygame.draw.rect(self.canvas, color, (x, self.height - h, bar_w, h))
            peak_y = self.height - int(self.peaks[i] * self.bar_max_h) - 3
            if self.peaks[i] > 0.02:
                pygame.draw.rect(self.canvas, self._band_to_color(hue, 0.45, 0.85), (x, peak_y, bar_w, 2))

    def _draw_radial_bar(self, angle_rad: float, length: float, color: tuple[int, int, int], inner_radius: int = 30, thickness: int = 20) -> None:
        """Dibuixa una línia des del centre cap enfora, en un angle donat (coordenades polars)."""
        if length < 1:
            return
        center_x, center_y = self.width // 2, self.height // 2
        start_point = (center_x + inner_radius * math.cos(angle_rad), center_y + inner_radius * math.sin(angle_rad))
        end_point = (center_x + (inner_radius + length) * math.cos(angle_rad), center_y + (inner_radius + length) * math.sin(angle_rad))
        pygame.draw.line(self.canvas, color, start_point, end_point, thickness)

    def _apply_pulse(self, color: tuple[int, int, int], pulse: float, floor: float = 0.3) -> tuple[int, int, int]:
        """Fon un color cap al fons quan el pols és baix; el mostra viu quan el pols és alt.

        'floor' és la visibilitat mínima entre beats (0.3 = sempre una mica visible, 1.0 = color complet).
        """
        blend = min(1.0, floor + pulse * 0.95)
        bg_r, bg_g, bg_b = self.bg_color
        r, g, b = color
        return (
            int(r * blend + bg_r * (1 - blend)),
            int(g * blend + bg_g * (1 - blend)),
            int(b * blend + bg_b * (1 - blend)),
        )