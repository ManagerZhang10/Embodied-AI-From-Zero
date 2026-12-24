"""推 T：用一个圆点把灰色的 T 推到绿色目标上。

物理、尺寸和颜色照搬 Diffusion Policy 的 PushT（MIT）。三条路线都用这一个环境。
"""

import os

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

import cv2
import numpy as np
import pygame
import pymunk
from shapely.geometry import Polygon
from shapely.ops import unary_union

SIZE = 512                                      # 桌面边长
GOAL = np.array([256.0, 256.0, np.pi / 4])      # 目标位置和朝向
DT, SUBSTEPS = 0.01, 10                         # 每个动作 0.1 秒
KP, KV = 100, 20
S = 30
BAR = [(-2 * S, S), (2 * S, S), (2 * S, 0), (-2 * S, 0)]
STEM = [(-S / 2, S), (-S / 2, 4 * S), (S / 2, 4 * S), (S / 2, S)]
GRAY, BLUE, GREEN = pygame.Color("LightSlateGray"), pygame.Color("RoyalBlue"), pygame.Color("LightGreen")


def lighter(c):
    return tuple(min(255, int(v * 1.2)) for v in c[:3])


class PushT:
    """状态是 5 个数：圆点 x、y，T 的 x、y 和角度。动作是圆点要去的位置。"""

    def __init__(self, state):
        self.space = pymunk.Space()
        self.space.damping = 0
        for a, b in [((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))]:
            self.space.add(pymunk.Segment(self.space.static_body, a, b, 2))
        self.agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        self.space.add(self.agent, pymunk.Circle(self.agent, 15))
        inertia = 2 * pymunk.moment_for_poly(1, BAR)
        self.block = pymunk.Body(1, inertia)
        parts = [pymunk.Poly(self.block, BAR), pymunk.Poly(self.block, STEM)]
        self.block.center_of_gravity = (parts[0].center_of_gravity + parts[1].center_of_gravity) / 2
        self.space.add(self.block, *parts)
        self.set_state(state)

    def set_state(self, state):
        state = [float(v) for v in state]
        self.agent.velocity = (0, 0)
        self.agent.position = state[0], state[1]
        self.block.angle = state[4]
        self.block.position = state[2], state[3]
        self.space.step(DT)

    @property
    def state(self):
        return np.array([*self.agent.position, *self.block.position, self.block.angle % (2 * np.pi)])

    def step(self, target):
        target = pymunk.Vec2d(float(target[0]), float(target[1]))
        for _ in range(SUBSTEPS):
            pull = KP * (target - self.agent.position) - KV * self.agent.velocity
            self.agent.velocity += pull * DT
            self.space.step(DT)
        return self.state

    @staticmethod
    def outline(pose):
        x, y, a = pose
        c, s = np.cos(a), np.sin(a)
        return [[(x + c * px - s * py, y + s * px + c * py) for px, py in part] for part in (BAR, STEM)]

    def coverage(self):
        """T 盖住了目标的百分之几，超过 95% 算做成。"""
        goal = unary_union([Polygon(p) for p in self.outline(GOAL)])
        block = unary_union([Polygon(p) for p in self.outline(self.state[2:])])
        return goal.intersection(block).area / goal.area

    def render(self, size=96):
        canvas = pygame.Surface((SIZE, SIZE))
        canvas.fill((255, 255, 255))
        for part in self.outline(GOAL):
            pygame.draw.polygon(canvas, GREEN, [(int(x), int(y)) for x, y in part])
        for a, b in [((5, 506), (5, 5)), ((5, 5), (506, 5)), ((506, 5), (506, 506)), ((5, 506), (506, 506))]:
            _fat_line(canvas, a, b, pygame.Color("LightGray"))
        centre = tuple(int(v) for v in self.agent.position)
        pygame.draw.circle(canvas, BLUE, centre, 15)
        pygame.draw.circle(canvas, lighter(BLUE), centre, 11)
        for part in self.outline(self.state[2:]):
            pts = [(int(x), int(y)) for x, y in part]
            pygame.draw.polygon(canvas, lighter(GRAY), pts)
            for a, b in zip(pts, pts[1:] + pts[:1]):
                _fat_line(canvas, a, b, GRAY)
        image = np.transpose(pygame.surfarray.array3d(canvas), (1, 0, 2))
        return cv2.resize(image, (size, size))


def _fat_line(canvas, a, b, color, radius=2):
    pygame.draw.lines(canvas, color, False, [a, b], radius * 2)
    ox, oy = abs(b[1] - a[1]), abs(b[0] - a[0])
    if ox == 0 and oy == 0:
        return
    k = radius / (ox * ox + oy * oy) ** 0.5
    ox, oy = round(ox * k), round(oy * k)
    pygame.draw.polygon(canvas, color, [(a[0] - ox, a[1] - oy), (a[0] + ox, a[1] + oy), (b[0] + ox, b[1] + oy), (b[0] - ox, b[1] - oy)])
    pygame.draw.circle(canvas, color, a, radius)
    pygame.draw.circle(canvas, color, b, radius)
