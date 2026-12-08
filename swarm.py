import pygame
import numpy as np
import common
from common import *
import matplotlib.pyplot as plt

cmap = plt.colormaps['hsv']

class Swarmulator():
    def __init__(self, pos, th):

        self.pos = pygame.Vector2(pos) # Represents the center of each agent, in pixels
        self.rect = pygame.Rect(self.pos, (AGENT_SIZE, AGENT_SIZE))
        self.surf = pygame.Surface((AGENT_SIZE, AGENT_SIZE), pygame.SRCALPHA)
        #pygame.draw.circle(self.surf, (0, 0, 0), (AGENT_SIZE/2, AGENT_SIZE/2), AGENT_SIZE/2)
        self.xdot = pygame.Vector2(0, 0) # Stays in truedist units

        self.th = th
        self.thdot = 0.0

    def calculate(self, swarm, boundaries=[]):

        # reset speeds
        self.xdot = pygame.Vector2(0,0)
        self.thdot = 0.0

        for other in swarm:
            if self.occluded_check(other, boundaries):
                mod = 0.05
            else:
                mod = 1
            # Notice when we input ourselves, we'll just add 0 and be okay
            pos_diff = (other.pos - self.pos) / SCALE # convert to truedist for calculations
            th_diff = other.th - self.th
            self.xdot += (I_att(pos_diff) * F(th_diff) - I_rep(pos_diff)) * mod
            self.thdot += (1 * G_sync(th_diff) * H(pos_diff)) * mod
            #print(G_sync(th_diff))
            #print(H(pos_diff))

        self.xdot *= 1/len(swarm)
        self.thdot *= common.K/len(swarm)

    def update(self, dt, boundaries=[]):

        step = self.xdot * dt * SCALE # convert back to pixels
        self.th = (self.th + self.thdot * dt) % (2 * math.pi) # restrict to unit circle
        self.rect.center = self.pos

        for axis in (0, 1):                    # 0 = x, 1 = y
            #old = self.pos[axis]
            self.pos[axis] += step[axis]
            self.rect.center = self.pos
            # collision - actual stopping
            """
            for b in boundaries:
                if self.rect.colliderect(b.rect):
                    self.pos[axis] = old
                    # self.pos[axis] = old - step[axis]
                    self.rect.center = self.pos
            """

    def draw(self, surf):

        #print(common.K, common.J)
        r, g, b, _ = cmap(self.th / (2 * math.pi)) # who cares about alpha
        color = (int(r * 255), int(g * 255), int(b * 255))
        pygame.draw.circle(surf, color, self.pos, AGENT_SIZE / 2)
        surf.blit(self.surf, self.rect)

    def occluded_check(self, other, boundaries):
        a = (int(self.pos.x), int(self.pos.y))          
        b = (int(other.pos.x), int(other.pos.y))
        return any(bd.rect.clipline(a, b) for bd in boundaries) # we need no line-clipping with any of our boundaries

        


