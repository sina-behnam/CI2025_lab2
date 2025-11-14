import numpy as np
import random
from collections import namedtuple
from tqdm import tqdm
from collections import deque, defaultdict


Individual = namedtuple('Individual', ['genotype', 'fitness'])

class Path:
    """
    This class can be named anything, But i named it Path because it contains methods related to paths in the TSP problems.
    """
    
    @staticmethod
    def fitness_fun(solution: np.ndarray, problem: np.ndarray) -> float:
        """
        Calcola la lunghezza totale del tour.
        Nota: fitness più basso = soluzione migliore.
        """
    # Shift del path per ottenere coppie consecutive (incluso ritorno all'origine)
        return np.sum(problem[solution, np.roll(solution, -1)])
    
    @staticmethod
    def random_path(problem) -> np.ndarray:
        return np.random.permutation(problem.shape[0])
    
    @staticmethod
    def check_validity(solution: np.ndarray, problem: np.ndarray) -> bool:
        '''
        Just I want to be sure that the solution is valid
        '''
        # there are no duplicate cities in the path and all cities are included
        return set(solution) == set(range(problem.shape[0]))
          
class MutationOperator:
    
    @staticmethod
    def swap(sol : Individual, problem : np.ndarray) -> Individual:
        new_path = sol.genotype.copy()
        idx1, idx2 = np.random.choice(len(new_path), size=2, replace=False)
        new_path[idx1], new_path[idx2] = new_path[idx2], new_path[idx1]
        new_fitness = Path.fitness_fun(new_path, problem)
        return Individual(genotype=new_path, fitness=new_fitness)
    
    @staticmethod
    def reverse(sol : Individual, problem : np.ndarray) -> Individual:
        '''
        Reverse mutation operator
        This operator selects a random segment of the path and reverses the order of the cities within that segment.
        '''
        new_path = sol.genotype.copy()
        idx1, idx2 = np.random.choice(len(new_path), size=2, replace=False)
        if idx1 > idx2:
            idx1, idx2 = idx2, idx1
        new_path[idx1:idx2+1] = new_path[idx1:idx2+1][::-1]
        new_fitness = Path.fitness_fun(new_path, problem)
        return Individual(genotype=new_path, fitness=new_fitness)
    
    @staticmethod
    def insertion(sol : Individual, problem : np.ndarray) -> Individual:
        new_path = sol.genotype.copy()
        idx1, idx2 = np.random.choice(len(new_path), size=2, replace=False)
        city = new_path[idx1]
        new_path = np.delete(new_path, idx1)
        new_path = np.insert(new_path, idx2, city)
        new_fitness = Path.fitness_fun(new_path, problem)
        return Individual(genotype=new_path, fitness=new_fitness)
    
    @staticmethod
    def greedy_2opt(sol: Individual, problem: np.ndarray) -> Individual:
        path = sol.genotype.copy()
        n = len(path)

        for i in range(n - 2):
            for j in range(i + 2, n):
                # Calculate cost change
                current_cost = problem[path[i], path[i+1]] + problem[path[j], path[(j+1)%n]]
                new_cost = problem[path[i], path[j]] + problem[path[i+1], path[(j+1)%n]]

                if new_cost < current_cost:  # Found improvement!
                    path[i+1:j+1] = path[i+1:j+1][::-1]
                    return Individual(genotype=path, fitness=Path.fitness_fun(path, problem))

        # No improvement found, return as is
        return Individual(genotype=path, fitness=Path.fitness_fun(path, problem))
    

    @staticmethod
    @staticmethod
    def fast_2opt(sol: Individual, problem: np.ndarray, max_attempts=15) -> Individual:
      """
      2-opt con calcolo incrementale della fitness.
      Evita di ricalcolare l'intero percorso.
      """
      path = sol.genotype.copy()
      n = len(path)
      current_fitness = sol.fitness

      for _ in range(max_attempts):
        i = np.random.randint(0, n - 2)
        j = np.random.randint(i + 2, n)

        # Delta fitness: solo 4 edge da controllare
        delta = ((problem[path[i], path[j]] + problem[path[i+1], path[(j+1) % n]])
                 - (problem[path[i], path[i+1]] + problem[path[j], path[(j+1) % n]]))

        if delta < 0:  # miglioramento trovato
            path[i+1:j+1] = path[i+1:j+1][::-1]
            current_fitness += delta
            return Individual(genotype=path, fitness=current_fitness)

    # Nessun miglioramento
      return Individual(genotype=path, fitness=current_fitness)

    @staticmethod
    def sub_or_opt(sol: Individual, problem: np.ndarray) -> Individual:
        """
        Inspired by Davide Candela idea in last lab lecture. (07-11-2025) \n
        Sub-Or-opt: Remove city B from triple (A,B,C), insert between (X,Y)
        """
        path = sol.genotype.copy()
        n = len(path)

        for i in range(n):
            a, b, c = path[i], path[(i+1)%n], path[(i+2)%n]

            # Cost of removing B: A-B-C becomes A-C
            removal_savings = problem[a, b] + problem[b, c] - problem[a, c]

            for j in range(n):
                x, y = path[j], path[(j+1)%n]

                # Skip if overlapping
                if b in [x, y] or a in [x, y] or c in [x, y]:
                    continue
                
                # Cost of inserting B: X-Y becomes X-B-Y
                insertion_cost = problem[x, b] + problem[b, y] - problem[x, y]

                # Net improvement?
                delta = insertion_cost - removal_savings

                if delta < 0:
                    # Build new path
                    new_path = []
                    for k in range(n):
                        if k == (i+1)%n:
                            continue  # Skip B
                        new_path.append(path[k])
                        if k == j:
                            new_path.append(b)  # Insert B after X

                    return Individual(genotype=np.array(new_path), 
                                    fitness=sol.fitness + delta)

        return sol
    
    @staticmethod
    def directed_3opt(sol: Individual, problem: np.ndarray, max_attempts=10) -> Individual:
        """
        3-opt \n 

        Considers all possible reconnections for directed graph edges for 3 selected edges. \n

        Inspired by Lin-Kernighan adaptations for asymmetric TSP problems. \n

        Developed by the help of ChatGPT ! \n
        """
        path = sol.genotype.copy()
        n = len(path)
        best_fitness = sol.fitness
        best_path = path.copy()
        
        for _ in range(max_attempts):
            # Select 3 random edges
            i, j, k = sorted(random.sample(range(n), 3))
            
            # All possible 3-opt reconnections for directed graph
            variants = [
                # Original: A-B-C-D
                lambda p: np.concatenate([p[:i+1], p[i+1:j+1], p[j+1:k+1], p[k+1:]]),
                # A-B reversed-C-D
                lambda p: np.concatenate([p[:i+1], p[i+1:j+1][::-1], p[j+1:k+1], p[k+1:]]),
                # A-C-B-D
                lambda p: np.concatenate([p[:i+1], p[j+1:k+1], p[i+1:j+1], p[k+1:]]),
                # A-C-B reversed-D
                lambda p: np.concatenate([p[:i+1], p[j+1:k+1], p[i+1:j+1][::-1], p[k+1:]]),
                # A-C reversed-B-D
                lambda p: np.concatenate([p[:i+1], p[j+1:k+1][::-1], p[i+1:j+1], p[k+1:]]),
                # A-C reversed-B reversed-D
                lambda p: np.concatenate([p[:i+1], p[j+1:k+1][::-1], p[i+1:j+1][::-1], p[k+1:]]),
            ]
            
            for variant_func in variants:
                try:
                    new_path = variant_func(path)
                    new_fitness = Path.fitness_fun(new_path, problem)
                    if new_fitness < best_fitness:
                        best_fitness = new_fitness
                        best_path = new_path.copy()
                except:
                    continue
        
        if best_fitness < sol.fitness:
            return Individual(genotype=best_path, fitness=best_fitness)
        return sol
    
    @staticmethod
    def negative_edge_finder(sol: Individual, problem: np.ndarray) -> Individual:
        """
        Finding the most negative edges are using them to improve the solution.

        The idea is to identify edges with negative costs that are not currently part of the solution path.
        """
        path = sol.genotype.copy()
        n = len(path)
        
        # Get edges in one directed form (current edges)
        current_edges = set()
        for i in range(n):
            current_edges.add((path[i], path[(i+1)%n]))
        
        # Find top negative edges
        negative_edges = []
        for i in range(n):
            for j in range(n):
                if i != j and problem[i,j] < 0 and (i,j) not in current_edges: # either negative or not in current path
                    negative_edges.append((problem[i,j], i, j))
        
        if not negative_edges: # if there is nothing (meaning that all edges are positive and in the path) return the same solution
            return sol
        
        # Sort by value (most negative first) 
        negative_edges.sort()
        
        # Try to incorporate the most negative edge
        for _, src, dst in negative_edges[:3]:  # Try top 3 :  becase the smallest all negative graph should have at least 3 negative edges
            # Find positions of src and dst in path
            src_pos = np.where(path == src)[0][0]
            dst_pos = np.where(path == dst)[0][0]
            
            # Try different ways to connect them
            new_path = path.copy()
            
            # Method 1: Move dst right after src
            if abs(src_pos - dst_pos) > 1:
                new_path = np.delete(new_path, dst_pos)
                insert_pos = src_pos if dst_pos > src_pos else src_pos - 1
                new_path = np.insert(new_path, insert_pos + 1, dst)
                
                new_fitness = Path.fitness_fun(new_path, problem)
                if new_fitness < sol.fitness:
                    return Individual(genotype=new_path, fitness=new_fitness)
                
            # I skipped other methods because i didn't find them useful in my tests.
            # But you can try it !! :)
        
        return sol
    
    
    
class CrossoverOperator:

    @staticmethod
    def inver_over_crossover(parent1: Individual, parent2: Individual, 
                             problem: np.ndarray, p=0.02) -> Individual:
        """
        Inver-Over: Single inversion using edge from parent2
        """
        child = parent1.genotype.copy()
        n = len(child)
        
        # Random starting city from parent1
        c = np.random.randint(n)
        pos_c = np.where(child == c)[0][0]
        
        # Select c' (next city)
        if np.random.random() < p:
            # Random
            c_prime = np.random.randint(n)
        else:
            # Inherit edge from parent2: what comes after c in parent2?
            pos_c_p2 = np.where(parent2.genotype == c)[0][0]
            c_prime = parent2.genotype[(pos_c_p2 + 1) % n]
        
        pos_c_prime = np.where(child == c_prime)[0][0]
        
        # Single inversion between c and c_prime
        if pos_c < pos_c_prime:
            child[pos_c+1:pos_c_prime+1] = child[pos_c+1:pos_c_prime+1][::-1]
        else:
            child[pos_c_prime+1:pos_c+1] = child[pos_c_prime+1:pos_c+1][::-1]
        
        return Individual(genotype=child, fitness=Path.fitness_fun(child, problem)) 
    
    @staticmethod
    def pmx_crossover(parent1: Individual, parent2: Individual, problem: np.ndarray) -> Individual:
        '''
        it like \n
        parent 1 : 1 2 3 | 4 5 6 | 7 8 9 \n
        parent 2 : 4 5 6 | 7 8 9 | 1 2 3 \n
        child    : - - - | 4 5 6 | - - - \n
        4 -> 1 \n
        5 -> 2 \n
        6 -> 3 \n
        then fill the rest from parent2 using mapping \n
        final child : 7 8 9 | 4 5 6 | 1 2 3 \n
        '''
        size = len(parent1.genotype)
        start, end = sorted(random.sample(range(size), 2))
        
        child = [-1] * size
        mapping = {}
        
        # Copy segment from parent1
        child[start:end+1] = parent1.genotype[start:end+1]
        for i in range(start, end+1):
            mapping[parent1.genotype[i]] = parent2.genotype[i]
        
        # Fill remaining from parent2
        for i in range(size):
            if child[i] == -1:
                gene = parent2.genotype[i]
                while gene in child:
                    gene = mapping.get(gene, gene)
                child[i] = gene
        
        return Individual(genotype=np.array(child), fitness=Path.fitness_fun(np.array(child), problem))
    
    @staticmethod
    def ox_crossover(parent1: Individual, parent2: Individual, problem: np.ndarray) -> Individual:
        '''
        It is like \n
        parent 1 : 1 2 | 3 4 5 | 6 7 8 \n
        parent 2 : 4 5 | 6 7 8 | 1 2 3 \n
        child    : - - | 3 4 5 | - - - \n 
        then fill the rest from parent2 in order \n
        final child : 6 7 | 3 4 5 | 8 1 2 \n
        '''
        size = len(parent1.genotype)
        start, end = sorted(random.sample(range(size), 2))

        # Copy segment from parent1
        child = np.full(size, -1, dtype=int)
        child[start:end+1] = parent1.genotype[start:end+1]

        # Fill remaining from parent2's order
        p2_filtered = [gene for gene in parent2.genotype if gene not in child]

        # Fill positions before segment
        child[:start] = p2_filtered[:start]
        # Fill positions after segment
        child[end+1:] = p2_filtered[start:]

        return Individual(genotype=child, fitness=Path.fitness_fun(child, problem))
    
    @staticmethod
    def edge_assembly_crossover(parent1: Individual, parent2: Individual, 
                               problem: np.ndarray) -> Individual:
        """
        Builds offspring by preserving good directed edges from parents \n 
        
        IT is specially for Asymmetric TSP problems. \n 

        The idea is: \n
            in asymmetric TSP, the cost from A to B may differ from B to A. \n 
            so we want to keep the directed edges with lower costs from both parents in the child. \n

        Steps: \n
        1. Create edge lists from both parents edges_p[city] = [(next_city, cost), ...] \n
        2. Combine edges, prioritizing lower cost edges from both parents by sorting    \n
        3. Build child path by traversing combined edges greedily: \n
        4. If stuck, randomly select next city from unvisited cities \n
        5. Return valid child individual \n

        Inspired by Edge recombination techniques for directed graphs. \n

        Developed by the help of ChatGPT ! \n 

        """
        n = len(parent1.genotype)
        
        # Build edge lists for both parents (directed)
        edges_p1 = defaultdict(list)
        edges_p2 = defaultdict(list)
        
        for i in range(n):
            next_city = parent1.genotype[(i+1)%n]
            edges_p1[parent1.genotype[i]].append((next_city, problem[parent1.genotype[i], next_city]))
            
            next_city = parent2.genotype[(i+1)%n]
            edges_p2[parent2.genotype[i]].append((next_city, problem[parent2.genotype[i], next_city]))
        
        # Combine edges, prioritizing lower cost
        combined_edges = defaultdict(list)
        for city in range(n):
            # GEt all edges from both parents
            all_edges = edges_p1[city] + edges_p2[city]
            all_edges.sort(key=lambda x: x[1])  # Sort by cost
            combined_edges[city] = [e[0] for e in all_edges]  # Keep destinations
        
        # Greedy Pasth Creation for child
        child = []
        unvisited = set(range(n)) # set all cities as unvisited
        current = random.randint(0, n-1) # random start city
        
        while unvisited:
            child.append(current)
            unvisited.discard(current) # removing current from unvisited
            
            if not unvisited:
                break
            
            # Choose next city from combined edges
            candidates = [c for c in combined_edges[current] if c in unvisited]
            
            if candidates:
                # Prefer the first (lowest cost) available
                current = candidates[0]
            else:
                # Random from unvisited
                current = random.choice(list(unvisited))
        
        return Individual(genotype=np.array(child), 
                         fitness=Path.fitness_fun(np.array(child), problem))
    
class SelectionMethod:

    @staticmethod
    def roulette_wheel(population: list[Individual]) -> Individual:
     """
     Roulette Wheel Selection:
     Probabilità inversamente proporzionale alla fitness (più bassa = migliore).
     """
    # Convert fitness in "scores" (più basso = più probabile)
     fitness_values = np.array([ind.fitness for ind in population], dtype=float)
    # Evita divisione per zero
     scores = 1.0 / (fitness_values + 1e-9)
     probabilities = scores / scores.sum()

    # Scelta basata su distribuzione di probabilità
     return np.random.choice(population, p=probabilities)

    
    @staticmethod
    def tournament_selection(population : list[Individual], tournament_size=3) -> Individual:
        tournament = random.sample(population, tournament_size)
        tournament.sort(key=lambda ind: ind.fitness, reverse=False)
        return tournament[0]
    
class EvolutionaryAlgorithm:
    def __init__(self,
                 problem: np.ndarray,
                 population_size: int,
                 offspring_size: int,
                 mutation_operator: callable,
                 crossover_operator: callable,
                 selection_method: callable):
        
        self.problem = problem
        self.population_size = population_size
        self.offspring_size = offspring_size
        self.mutation_operator = mutation_operator
        self.crossover_operator = crossover_operator
        self.selection_method = selection_method
        self.current_population = self.initialize_population()
    
    def initialize_population(self) -> list[Individual]:
        population = []

        for i in range(self.population_size):
            genotype = Path.random_path(self.problem).copy()
            fitness = Path.fitness_fun(genotype, self.problem)
            individual = Individual(genotype=genotype, fitness=fitness)
            population.append(individual)

        return population
    
    def evaluate_population(self, offspring : list[Individual]) -> list[Individual]:
        '''
        Combine current population and offspring, sort by fitness, and select the best individuals to form the new population.
        '''
        combined = self.current_population + offspring
        combined.sort(key=lambda ind: ind.fitness, reverse=False)
        return combined[:self.population_size]
    
    def run(self, generations: int, mutation_rate=0.1):
        history = []

        print("Starting Evolutionary Algorithm...")
        print("Initial best fitness:", self.current_population[0].fitness)
        # -------- Generation Loop --------
        for generation in tqdm(range(generations), desc="Generations"):
            offspring = []
            # -------- Generate Offspring --------
            for _ in range(self.offspring_size):
                # -------- Selection --------
                parent1 = self.selection_method(self.current_population)
                # -------- Crossover / Mutation --------
                if random.random() > mutation_rate:
                    parent2 = self.selection_method(self.current_population)
                    child = self.crossover_operator(parent1, parent2, self.problem)
                else:
                    child = self.mutation_operator(parent1, self.problem)

                offspring.append(child)
            # -------- Evaluate and Create New Population --------
            self.current_population = self.evaluate_population(offspring)

            history.append(self.current_population[0].fitness)

        return self.current_population, history