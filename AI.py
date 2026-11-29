import pygame

from Model import *

model = Network(3)

model.add(Node('i1'), 0)
model.add(Node('i2'), 0)

model.add(Node('h1'), 1)
model.add(Node('h2'), 1)
model.add(Node('h3'), 1)

out1 = model.add(Node('safe'), 2)
out2 = model.add(Node('unsafe'), 2)

model.add_connections(0, 1)
model.add_connections(1, 2)

"""
with open("berry.model") as f:
    values = f.read().split(";")
    weights = list(map(float, values[0].split(",")))
    biases = list(map(float, values[1].split(",")))
    model.restore_values([weights, biases])
#"""

def render_dataset(path):
    with open(path) as f:
        data = json.load(f)
    pygame.init()
    screen = pygame.display.set_mode((480,360), pygame.RESIZABLE)
    width, height = 480, 360
    while True:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                old_model = model.save_values()
                with open("berry.model", "w") as f:
                    f.write(";".join([",".join(map(str, old_model[0])),
                            ",".join(map(str, old_model[1]))])
                            )
                pygame.quit()
                exit()
            if event.type == pygame.VIDEORESIZE:
                width, height = event.w, event.h

        screen.fill((20, 20, 20))

        print(f"Score: {model.learn(0.1, data)}")

        surface = pygame.Surface((width, height))
        pixels = pygame.PixelArray(surface)
        for y in range(height):
            for x in range(width):
                model.calculate([x/width, y/height])
                if out1.value > out2.value:
                    color = (80, 120, 160)  # blue
                else:
                    color = (215, 60, 60)  # red
                pixels[x, y] = surface.map_rgb(color)

        del pixels
        screen.blit(surface, (0, 0))

        for i in data:
            datapoint = data[i]
            if datapoint["output"]["unsafe"] == 1:
                color = (250, 50, 50)
            else:
                color = (50, 200, 150)
            x = datapoint["input"]["i1"] * width
            y = datapoint["input"]["i2"] * height
            pygame.draw.circle(screen, color, (x, y), min(width / 50, height / 50))

        pygame.display.flip()

if __name__ == "__main__":
    render_dataset("berry.json")