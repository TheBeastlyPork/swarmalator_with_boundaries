import pygame, sys, random
from swarm import *
from boundary import *
import common # so we can actually change values
from common import *
from measures import *

pygame.init()
running = True

show_hud = True
hud_lines = []
frame = 0
HUD_EVERY = 5  

screen = pygame.display.set_mode((SCREEN_WIDTH, SCREEN_HEIGHT), pygame.RESIZABLE)
pygame.display.set_caption("Swarmalator Modelling")
clock = pygame.time.Clock()
font = pygame.font.SysFont("OCR A Extended", 18)

boundaries = []

ring_split = Boundary((SCREEN_WIDTH/2, 0), (10, 2 * SCALE)) # ring-splitter
ring_split.rect.bottom = SCREEN_HEIGHT/2
boundaries.append(ring_split)

ring_split_under = Boundary((SCREEN_WIDTH/2, 0), (10, 2 * SCALE)) # ring-splitter on bottom 
ring_split_under.rect.top = SCREEN_HEIGHT/2
boundaries.append(ring_split_under)

#boundaries.append(Boundary((SCREEN_WIDTH/2, SCREEN_HEIGHT/2), (50,50))) # box in center

def approximate_circle(radius=0.2, cell=6):        # radius in MODEL units, cell in pixels
    W, H, S = common.SCREEN_WIDTH, common.SCREEN_HEIGHT, common.SCALE
    cx, cy = W / 2, H / 2
    size_px = radius * S
    out = []
    n = max(1, int(round(2 * size_px / cell)))      # number of strips
    strip_h = 2 * size_px / n
    for k in range(n):
        dy = -size_px + (k + 0.5) * strip_h
        half = math.sqrt(max(size_px ** 2 - dy ** 2, 0.0))
        out.append(Boundary((cx, cy + dy),
                            (max(1, int(round(2 * half))), max(1, int(math.ceil(strip_h))))))
    return out

#boundaries.extend(approximate_circle(radius=0.75))  # 0.20 model units = 30 px

'''
# star from claude
CX, CY = SCREEN_WIDTH / 2, SCREEN_HEIGHT / 2

boundaries = [
    Boundary((CX + 0, CY + -144), (12, 12)),
    Boundary((CX + 0, CY + -132), (12, 12)),
    Boundary((CX + 0, CY + -120), (12, 12)),
    Boundary((CX + 0, CY + -108), (36, 12)),
    Boundary((CX + 0, CY + -96), (36, 12)),
    Boundary((CX + 0, CY + -84), (60, 12)),
    Boundary((CX + 0, CY + -72), (60, 12)),
    Boundary((CX + 0, CY + -60), (60, 12)),
    Boundary((CX + 0, CY + -48), (204, 12)),
    Boundary((CX + 0, CY + -36), (252, 12)),
    Boundary((CX + 0, CY + -24), (228, 12)),
    Boundary((CX + 0, CY + -12), (204, 12)),
    Boundary((CX + 0, CY + 0), (156, 12)),
    Boundary((CX + 0, CY + 12), (132, 12)),
    Boundary((CX + 0, CY + 24), (132, 12)),
    Boundary((CX + 0, CY + 36), (132, 12)),
    Boundary((CX + 0, CY + 48), (132, 12)),
    Boundary((CX + 0, CY + 60), (132, 12)),
    Boundary((CX + -48, CY + 72), (60, 12)),
    Boundary((CX + 48, CY + 72), (60, 12)),
    Boundary((CX + -54, CY + 84), (48, 12)),
    Boundary((CX + 54, CY + 84), (48, 12)),
    Boundary((CX + -66, CY + 96), (24, 12)),
    Boundary((CX + 66, CY + 96), (24, 12)),
    Boundary((CX + -78, CY + 108), (24, 12)),
    Boundary((CX + 78, CY + 108), (24, 12)),
]'''

# boxing in the swarm
#boundaries.append(Boundary((SCREEN_WIDTH/2, SCREEN_HEIGHT/2+200), (400,40)))
#boundaries.append(Boundary((SCREEN_WIDTH/2, SCREEN_HEIGHT/2-200), (400,40)))
#boundaries.append(Boundary((SCREEN_WIDTH/2+200, SCREEN_HEIGHT/2), (40,400)))
#boundaries.append(Boundary((SCREEN_WIDTH/2-200, SCREEN_HEIGHT/2), (40,400)))

swarm = []
for i in range(0, SWARM_SIZE): 
    while True:
        randx = random.randint(0, SCREEN_WIDTH - AGENT_SIZE)
        randy = random.randint(0, SCREEN_HEIGHT - AGENT_SIZE)
        if not any(b.rect.inflate(AGENT_SIZE * 10, AGENT_SIZE* 10).collidepoint(randx, randy) for b in boundaries): # ensure we don't hit the boundary
            break
    randth = random.random() * 2 * np.pi
    new_agent = Swarmulator((randx,randy), randth)
    swarm.append(new_agent)

while running:

    screen.fill((232, 234, 230))


    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False
        elif event.type == pygame.KEYDOWN:
            if event.key == pygame.K_UP:    common.K += 0.1
            if event.key == pygame.K_DOWN:  common.K -= 0.1
            if event.key == pygame.K_RIGHT: common.J += 0.1
            if event.key == pygame.K_LEFT:  common.J -= 0.1
            if event.key == pygame.K_h:     show_hud = not show_hud

    for a in swarm: a.calculate(swarm, boundaries)
    for a in swarm: a.update(DT, boundaries)
    for a in swarm: a.draw(screen)

    for b in boundaries: b.draw(screen)

    label = font.render(f"J = {common.J:.3f}   K = {common.K:.3f}", True, (40, 40, 40))
    screen.blit(label, (10, 10))

    # display measures
    frame += 1
    if show_hud and frame % HUD_EVERY == 0:
        m = measure_all(swarm, boundaries)
        hud_lines = [f"{name:<13}{val:+8.3f}" for name, val in m.items()]

    if show_hud:
        y = 10 + font.get_linesize()           # start just below the J/K line
        for line in hud_lines:
            screen.blit(font.render(line, True, (40, 40, 40)), (10, y))
            y += font.get_linesize()

    clock.tick(FPS)
    pygame.display.flip()

pygame.quit()
sys.exit()