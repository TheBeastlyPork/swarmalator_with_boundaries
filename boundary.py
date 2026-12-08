import pygame
import numpy as np
import common
from common import *
import matplotlib.pyplot as plt

class Boundary():
    def __init__(self, center, size):

        self.rect = pygame.Rect((0,0), size)
        self.rect.center = center
        self.surf = pygame.Surface(size, pygame.SRCALPHA)
        self.surf.fill((0,0,0, 125))

    def update(self):

        pass

    def draw(self, surf):

        surf.blit(self.surf, self.rect)