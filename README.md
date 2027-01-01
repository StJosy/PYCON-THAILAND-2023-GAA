# Genetic Algorithms in Python Workshop

## Overview
This repository contains two distinct examples of solving classic optimization problems using genetic algorithms in Python. These examples are part of a workshop designed to teach the principles and implementation of genetic algorithms.

## Examples

### 1. Traveling Salesman Problem (TSP)
Santa Claus needs to find the shortest route to deliver gifts worldwide. This example demonstrates how to solve the TSP using a genetic algorithm.

- **Location**: `TSP-Solver/src/Santa_travel.py`
- **Data**: `TSP-Solver/data/santaDistance01.json`
- **Run**: `python TSP-Solver/src/Santa_travel.py`
- **Expect**: a table with one line per generation, the best route and its total distance, then a window with the graph. There is no fixed random seed, so the route differs from run to run; the shortest possible one is 2085.

`TSP-Solver/src/Santa_travel_backup.py` is an earlier version with a fixed random seed. It runs the same way.

### 2. Knapsack Problem
Santa must select the most optimal assortment of gifts subject to weight constraints. This example illustrates the application of a genetic algorithm to solve the Knapsack Problem.

- **Location**: `Knapsack-Problem/src/Santa_bag.py`
- **Run**: `python Knapsack-Problem/src/Santa_bag.py`
- **Expect**: a table with one line per generation, then the chosen gifts with their total value and weight.

### Templates
`deap_template.py`, and `deap_template_with_comments.py` with explanations, are starting points for your own problem. Write your fitness calculation into `evaluate` first; until then they stop with `NameError: name 'fitness' is not defined`.

## Getting Started

### Prerequisites
- Python 3.x
- DEAP
- NumPy
- NetworkX (for TSP visualization)
- Matplotlib (for TSP visualization)

Install all required packages using:

```bash
pip install -r requirements.txt
```
