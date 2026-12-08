import math
import pygame

AGENT_SIZE = 10 # Diameter
SWARM_SIZE = 100
FPS = 60
SCREEN_WIDTH = 800
SCREEN_HEIGHT = 600
DT = 0.3
SCALE = 150 # Represents pixels/truedist

# Parameters for the swarmulator formula
J = 1 # Amplifies effect of phase differences on position
K = 0.5 # Amplies effect of phase differences on phase change

# Notice there are other valid choices for these functions
def I_att(diff):
    if diff.length() != 0:
        return diff / diff.length() # diff is a Vector2, but length is magnitude
    return pygame.Vector2(0, 0)
def I_rep(diff):    
    if diff.length() != 0:
        return diff / (max(diff.length(), 0.05) ** 2) # avoid blowup
    return pygame.Vector2(0, 0)
"""def I_att(diff):
    dist = max(math.fabs(diff[0]),math.fabs(diff[1]))
    if dist != 0:
        return diff / dist # diff is a Vector2, but length is magnitude
    return pygame.Vector2(0, 0)
def I_rep(diff):
    dist = max(math.fabs(diff[0]),math.fabs(diff[1]))
    if dist != 0:
        return diff / (max(dist, 0.05) ** 2) # avoid blowup
    return pygame.Vector2(0, 0)"""
def F(diff):
    return 1 + J * math.cos(diff)

def G_sync(diff):
    return math.sin(diff)
def H(diff):
    if diff.length() != 0:
        return 1 /  max(diff.length(), 0.05) # avoid blowup
    return 0
"""def H(diff):
    dist = max(math.fabs(diff[0]),math.fabs(diff[1]))
    if dist != 0:
        return 1 /  max(dist, 0.05) # avoid blowup
    return 0"""