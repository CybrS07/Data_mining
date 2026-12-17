import pandas as pd, numpy as np, networkx as nx
import matplotlib.pyplot as plt
from networkx.algorithms.community import louvain_communities, modularity
from sklearn.metrics import adjusted_rand_score
from pathlib import Path

HERE = Path(__file__).parent   # folder this script is in (CSVs must be here)

print('networkx version:', nx.__version__)   # should be 3.0 or higher

# =====================================================================
# Part A: Load, Clean and Build the Graph
# =====================================================================

# ---- A1. Load and inspect ----
emp = pd.read_csv(HERE / 'nexora_employees.csv')
msg = pd.read_csv(HERE / 'nexora_messages.csv')
print(emp.shape, msg.shape)                   # expected: (118, 5) (677, 3)
print(emp.head())
print(emp.department.value_counts())
print(msg.describe())

# ---- A2. Clean and aggregate ----
m = msg[msg.sender_id != msg.receiver_id].copy()          # drop self-messages
m['a'] = m[['sender_id', 'receiver_id']].min(axis=1)
m['b'] = m[['sender_id', 'receiver_id']].max(axis=1)
edges = m.groupby(['a', 'b'], as_index=False)['messages_per_month'].sum()
print(len(edges), edges.messages_per_month.sum())         # expected: 574 5523

# ---- A3. Build the weighted graph ----
G = nx.Graph()
G.add_nodes_from(emp.emp_id)                               # add ALL employees first
G.add_weighted_edges_from(edges.itertuples(index=False, name=None), weight='weight')
print(G.number_of_nodes(), G.number_of_edges(), round(nx.density(G), 4))  # 118 574 0.0832
iso = list(nx.isolates(G))
print('Isolated employees:', iso)                          # E017, E024, E055
print(emp[emp.emp_id.isin(iso)])                           # all Junior, 0.1 years tenure
G.remove_nodes_from(iso)
print(G.number_of_nodes(), G.number_of_edges())            # 115 574

# The three isolated employees (E017 Engineering, E024 Sales, E055 Marketing)
# are new joiners (tenure 0.1 years) with no messages yet. They are left out
# of the clustering and should simply be seated with their own department.

# =====================================================================
# Part B: Run Louvain and Profile the Communities
# =====================================================================
comms = louvain_communities(G, weight='weight', resolution=1.0, seed=42)
comms = sorted(comms, key=len, reverse=True)               # C0 = largest
label = {n: k for k, c in enumerate(comms) for n in c}
print(len(comms), [len(c) for c in comms])                 # 7 [30, 21, 16, 13, 12, 12, 11]
print('Q =', round(modularity(G, comms, weight='weight'), 4))  # Q = 0.6435
emp['community'] = emp.emp_id.map(label)

for k, c in enumerate(comms):
    sub = emp[emp.community == k]
    print(f'C{k}: size {len(c)}, internal density {nx.density(G.subgraph(c)):.3f}')
    print('    departments:', sub.department.value_counts().to_dict())
    print('    floors:', sorted(sub.office_floor.unique().tolist()))

# Community profile table
names = {
    0: 'Customer-Facing (Sales + Support)',
    1: 'Corporate Services (Finance + HR)',
    2: 'Engineering Team - Floor 3',
    3: 'Engineering Team - Floor 5',
    4: 'Marketing',
    5: 'Data Science Core',
    6: 'Product Launch Squad (cross-dept)',
}
profile = pd.DataFrame([{
    'Comm.': f'C{k}',
    'Size': len(c),
    'Departments (counts)': emp[emp.community == k].department.value_counts().to_dict(),
    'Floors': sorted(emp[emp.community == k].office_floor.unique().tolist()),
    'Internal density': round(nx.density(G.subgraph(c)), 3),
    'Name': names[k],
} for k, c in enumerate(comms)])
pd.set_option('display.max_colwidth', None, 'display.width', 200)
print(profile.to_string(index=False))

"""
 Comm | Size | Departments                                   | Floors     | Density | Name
 C0   | 30   | Sales 18, Customer Support 12                 | 1          | 0.453   | Customer-Facing (Sales + Support)
 C1   | 21   | Finance 13, Human Resources 8                 | 6          | 0.295   | Corporate Services (Finance + HR)
 C2   | 16   | Engineering 16                                | 3          | 0.425   | Engineering Team - Floor 3
 C3   | 13   | Engineering 13                                | 5          | 0.372   | Engineering Team - Floor 5
 C4   | 12   | Marketing 12                                  | 2          | 0.455   | Marketing
 C5   | 12   | Data Science 12                               | 4          | 0.500   | Data Science Core
 C6   | 11   | Data Sci 4, Marketing 3, Engineering 2, Sales 2| 1, 2, 3, 4 | 0.564   | Product Launch Squad (cross-dept)
"""
# =====================================================================
# Part C: Bridges and Trust
# =====================================================================

# ---- C1. Bridge employees ----
strength = dict(G.degree(weight='weight'))                 # total messages per person
ext = {}
for n in G:
    outside = sum(d['weight'] for _, v, d in G.edges(n, data=True) if label[v] != label[n])
    ext[n] = outside / strength[n]
ext = pd.Series(ext).sort_values(ascending=False)
top = emp.set_index('emp_id').loc[ext.index[:6], ['department', 'job_level', 'office_floor']]
print(top.assign(external_share=ext[:6].round(3)))

"""Answer C1:
Four of the top six bridges are from Human Resources (E078 HR Manager at 0.514,
then E086, E019, E068 at about 0.38), plus two Marketing staff (E012, E092).
HR naturally connects groups because hiring, onboarding, payroll and staff
issues mean they talk to people in every department. The Marketing pair link
the Marketing team with the cross-department launch group (C6)."""

# ---- C2. Seed stability ----
base = [label[n] for n in G]
for sd in range(5):
    cs = louvain_communities(G, weight='weight', seed=sd)
    ls = {n: k for k, c in enumerate(cs) for n in c}
    ari = adjusted_rand_score(base, [ls[n] for n in G])
    q = modularity(G, cs, weight='weight')
    print(f'seed {sd}: {len(cs)} communities, Q = {q:.4f}, ARI vs seed 42 = {ari:.3f}')

"""Answer C2:
 No. All five other seeds give exactly the same 7 communities (Q = 0.6435,
 ARI = 1.000 every time). The group structure is strong and not an accident
 of the random visiting order, so the COO can trust it fairly well. It still
 depends on other choices (e.g. the resolution parameter, only one quarter of
 data, and message counts not capturing face-to-face work).
"""
# =====================================================================
# Part D: Visualise
# =====================================================================
pos = nx.spring_layout(G, weight='weight', seed=7)
plt.figure(figsize=(10, 7))
nx.draw_networkx_edges(G, pos, alpha=0.15,
                       width=[0.3 + d['weight'] / 12 for _, _, d in G.edges(data=True)])
nx.draw_networkx_nodes(G, pos, node_color=[label[n] for n in G], cmap='tab10', vmin=0, vmax=9,
                       node_size=[25 + strength[n] / 1.6 for n in G])
for k, c in enumerate(comms):
    x, y = np.mean([pos[n] for n in c], axis=0)
    plt.text(x, y, f'C{k}', fontsize=13, weight='bold')
plt.title('Nexora collaboration network: Louvain communities')
plt.axis('off')
plt.savefig(HERE / 'Lab3_012_network.png', dpi=150, bbox_inches='tight')
plt.show()

""" Answer D:
C0 (Sales + Customer Support) looks the most self-contained: only about 4.5%
of its members' messages go outside the group, the lowest of all seven.
"""
# =====================================================================
# Part E: Answer the COO
# =====================================================================
COO_ANSWERS = """
1. How many groups? There are seven natural working groups: Sales with Customer
   Support (30 people), Finance with HR (21), two separate Engineering teams (16 on
   floor 3 and 13 on floor 5), Marketing (12), Data Science (12), and a mixed group of
   11 people from Data Science, Marketing, Engineering and Sales. Three new joiners
   (E017, E024, E055) have no messages yet and should sit with their departments.

2. Do they match departments? Mostly, but not fully. Engineering behaves like two
   separate teams, probably split by floor or product. Sales and Customer Support work
   as one unit, as do Finance and HR, since their daily work is tightly linked. The
   mixed group of 11 crosses four departments and floors; it is most likely the
   informal team formed around the recent product launch.

3. Who are the bridges? Mainly HR staff (E078, E086, E019, E068), with E078 sending
   over half of their messages outside their own group, plus two Marketing staff
   (E012, E092). HR deals with every department, so it links teams naturally.

4. How far to trust this? Quite well. Re-running with five different random seeds
   gave exactly the same seven groups every time. However, it reflects one quarter of
   message counts only, so it should guide seating rather than decide it alone.
"""
print(COO_ANSWERS)