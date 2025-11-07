# Evolutionary Algorithm for diverse type of TSP problems

This repository contains an implementation of an Evolutionary Algorithm (EA) for the course Computation Intelligence at Politecnico di Torino. The EA is designed to solve various types of Traveling Salesman Problems (TSP), including symmetric, asymmetric, and problems with negative edge weights.

## Problem Types

- **G-type Problems**: Symmetric Positive TSP instances where the distance from city A to city B is the same as from city B to city A. 
    - In these sets of problems, we have taken advantage of **Triangle Inequality** property.

- **R1-type Problems**: Asymmetric TSP instances where the distance from city A to city B may differ from the distance from city B to city A.

- **R2-type Problems**: TSP instances that may include negative edge weights, adding complexity to the optimization process.

### Implemetation Structure

- `tsp.py`: Defines the TSP problem structure, and problem overview and Testing functions.

- `lab2/`: Directory containing problem instances in NumPy format.

- `ea.py`: Contains the main components of the Evolutionary Algorithm, including mutation and crossover operators, selection methods, and the EA loop.

- `R_types.ipynb`: A Jupyter notebook dedicated to R1 and R2 type problems, where we are dealing with asymmetric TSP instances (R1) and negative edge weights (R2).

- `G_types.ipynb`: A Jupyter notebook focused on G-type problems, which are symmetric TSP instances.

- `hill_climbing.py` (Additionall): A short implementation of a simple Hill Climbing algorithm just for comparison purposes.


### Evolutionary Algorithm 

We have developed a simple Evolutionary Algorithm that start with a randomly initialized population of candidate solutions. The algorithm iteratively evolves the population through selection, crossover, and mutation operations.

#### Selection Operations

- **Selection**: We have implemented Tournament Selection and Roulette Wheel Selection methods to choose parents for the next generation.

#### Evalution Strategy

By combination of current population and offspring population and then selecting the best individuals among them.

#### Operators

You can find the details of implemented operators in `ea.py`. with their docstrings, that include the required explanations. 

### Consent

We have used ChatGPT mainly for 2 operations functions where it mentioned in their docstrings. The most and reset of implementation is our own work combined with help of Github Copilot for code autocompletion.


