import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from easyicu.research_agent.execution.runners.association_publication_figure_renderer import _inset_forest_row_labels


def test_association_forest_labels_do_not_interleave():
    fig, ax = plt.subplots(figsize=(7.2, 1.2))
    labels = [f'Synthetic comparison {name} with a longer description of the contrast' for name in ('alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta')]
    ax.set_yticks(range(len(labels)), labels)
    _inset_forest_row_labels(ax)
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    boxes = [text.get_window_extent(renderer) for text in ax.texts]
    assert all(not box.overlaps(other) for index, box in enumerate(boxes) for other in boxes[index + 1:])
    plt.close(fig)
