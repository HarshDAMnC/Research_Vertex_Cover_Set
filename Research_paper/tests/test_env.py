import numpy, scipy, pandas, sklearn, networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import highspy
from networkx.algorithms.approximation import treewidth_min_degree
from scipy.optimize import milp, LinearConstraint, Bounds


def test_networkx_and_treewidth():
    G = nx.cycle_graph(6)
    width, _ = treewidth_min_degree(G)
    assert width == 2          # a cycle has treewidth 2


def test_degeneracy():
    G = nx.complete_graph(5)
    assert max(nx.core_number(G).values()) == 4


def test_ilp_vertex_cover_on_path():
    # Path with 4 vertices: minimum vertex cover has size 2
    G = nx.path_graph(4)
    n = G.number_of_nodes()
    A = []
    for u, v in G.edges():
        row = [0] * n
        row[u] = row[v] = 1
        A.append(row)
    res = milp(c=[1] * n,
               constraints=LinearConstraint(A, lb=1, ub=float("inf")),
               integrality=[1] * n,
               bounds=Bounds(0, 1))
    assert round(res.fun) == 2


def test_pdf_figure(tmp_path):
    plt.plot([1, 2, 3], [1, 4, 9], marker="o")
    out = tmp_path / "t.pdf"
    plt.savefig(out, bbox_inches="tight")
    assert out.exists()