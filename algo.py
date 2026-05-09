import random

def sphere_function(x):
    return x[0] ** 2 + x[1] ** 2

def beale_function(x):
    return (1.5 - x[0] + x[0] * x[1]) ** 2 + (2.25 - x[0] + x[0] * x[1] ** 2) ** 2 + (2.625 - x[0] + x[0] * x[1] ** 3) ** 2

def init_particles(size, domain):
    particles = []
    for i in range(size):
        x = [random.uniform(domain[0][0], domain[0][1]), random.uniform(domain[0][0], domain[0][1])]
        v = [random.uniform(-1, 1), random.uniform(-1, 1)]
        particles.append({'x': x, 'v': v, 'pbest': x})
    return particles

def update_velocity(particles, gbest, w=0.7, c1=1.5, c2=1.5):
    for particle in particles:
        r1 = random.random()
        r2 = random.random()
        particle['v'][0] = w * particle['v'][0] + c1 * r1 * (particle['pbest'][0] - particle['x'][0]) + c2 * r2 * (gbest[0] - particle['x'][0])
        particle['v'][1] = w * particle['v'][1] + c1 * r1 * (particle['pbest'][1] - particle['x'][1]) + c2 * r2 * (gbest[1] - particle['x'][1])

def update_position(particles, domain):
    for particle in particles:
        particle['x'][0] += particle['v'][0]
        particle['x'][1] += particle['v'][1]
        if particle['x'][0] < domain[0][0]:
            particle['x'][0] = domain[0][0]
        if particle['x'][0] > domain[0][1]:
            particle['x'][0] = domain[0][1]
        if particle['x'][1] < domain[1][0]:
            particle['x'][1] = domain[1][0]
        if particle['x'][1] > domain[1][1]:
            particle['x'][1] = domain[1][1]

def update_bests(particles, fitness_function):
    for particle in particles:
        if fitness_function(particle['x']) < fitness_function(particle['pbest']):
            particle['pbest'] = particle['x']
    gbest = particles[0]['pbest']
    for particle in particles:
        if fitness_function(particle['pbest']) < fitness_function(gbest):
            gbest = particle['pbest']
    return gbest

def pso(fitness_function, domain, size=300, max_iter=100000):
    particles = init_particles(size, domain)
    gbest = update_bests(particles, fitness_function)
    for i in range(max_iter):
        update_velocity(particles, gbest)
        update_position(particles, domain)
        update_bests(particles, fitness_function)
    return gbest

print(pso(beale_function, domain=[[-4.5, 4.5], [-4.5, 4.5]]))