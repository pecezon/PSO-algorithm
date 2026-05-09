import os
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from algo import pso, beale_function, sphere_function

def generate_animation(fitness_function, func_name, domain, min_val_pos, size=30, max_iter=60, output_dir='animations'):
    # Crear directorio si no existe
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Generando animación para {func_name}...")
    gbest, history = pso(fitness_function, domain=domain, size=size, max_iter=max_iter, return_history=True)

    # Crear grid
    x_vals = np.linspace(domain[0][0], domain[0][1], 100)
    y_vals = np.linspace(domain[1][0], domain[1][1], 100)
    X, Y = np.meshgrid(x_vals, y_vals)

    Z = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Z[i, j] = fitness_function([X[i, j], Y[i, j]])

    fig, ax = plt.subplots(figsize=(8, 6))
    
    # Escala logaritmica para funciones que crecen muy rapido (como Beale)
    Z_plot = np.log(Z + 1) if func_name == 'Beale' else Z
    contour = ax.contourf(X, Y, Z_plot, levels=50, cmap='viridis', alpha=0.8)
    label = 'Fitness (Log)' if func_name == 'Beale' else 'Fitness'
    fig.colorbar(contour, ax=ax, label=label)

    # Mostrar mínimo global teórico
    ax.plot([min_val_pos[0]], [min_val_pos[1]], 'r*', markersize=15, label='Mínimo Global')

    # Configurar scatter
    scatter = ax.scatter([], [], c='cyan', s=30, edgecolors='white', label='Partículas')
    ax.set_xlim(domain[0][0], domain[0][1])
    ax.set_ylim(domain[1][0], domain[1][1])
    ax.legend(loc='upper right' if func_name == 'Sphere' else 'lower left')

    def init():
        scatter.set_offsets(np.empty((0, 2)))
        return scatter,

    def update(frame):
        positions = history[frame]
        scatter.set_offsets(positions)
        ax.set_title(f"PSO - {func_name} Convergence (Generación {frame + 1}/{len(history)})")
        return scatter,

    ani = animation.FuncAnimation(fig, update, frames=len(history), init_func=init, blit=True)

    output_path = os.path.join(output_dir, f'{func_name.lower()}_pso.gif')
    ani.save(output_path, writer='pillow', fps=10)
    print(f"✅ Animación guardada en {output_path}")
    plt.close(fig)

if __name__ == '__main__':
    # Generar animacion para Beale
    generate_animation(
        fitness_function=beale_function, 
        func_name='Beale', 
        domain=[[-4.5, 4.5], [-4.5, 4.5]], 
        min_val_pos=[3.0, 0.5],
        max_iter=60
    )
    
    # Generar animacion para Sphere
    generate_animation(
        fitness_function=sphere_function, 
        func_name='Sphere', 
        domain=[[-100, 100], [-100, 100]], 
        min_val_pos=[0.0, 0.0],
        max_iter=100  # Sphere en un dominio de -100,100 toma un poco mas de pasos en verse visualmente atractivo
    )
