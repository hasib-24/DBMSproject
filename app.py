from flask import Flask, render_template, request, redirect, url_for, session
import pandas as pd
from itertools import combinations
import os
import uuid
import graphviz
import base64
import json

app = Flask(__name__)
app.secret_key = 'secret123'
TMP_FOLDER = 'tmp'
os.makedirs(TMP_FOLDER, exist_ok=True)

# ---------- CSV Cleaning ----------
def clean_csv_file(file):
    df = pd.read_csv(file)
    df = df.drop_duplicates()
    numeric_columns = df.select_dtypes(include=['float64', 'int64']).columns
    if not numeric_columns.empty:
        df[numeric_columns] = df[numeric_columns].fillna(df[numeric_columns].mean())
    categorical_columns = df.select_dtypes(include=['object']).columns
    if not categorical_columns.empty:
        df[categorical_columns] = df[categorical_columns].fillna(df[categorical_columns].mode().iloc[0])
    df = df.dropna(how='all')
    df = df.dropna(axis=1, how='all')
    return df

# ---------- 1NF Decomposition ----------
def is_atomic(val):
    if pd.isnull(val):
        return True
    if isinstance(val, (list, dict, set, tuple)):
        return False
    # Heuristic: treat as not atomic if common delimiters found
    if isinstance(val, str) and (',' in val or ';' in val or '|' in val):
        return False
    return True

def decompose_1nf(df):
    """
    Decompose the dataframe into 1NF:
    - All attributes are atomic
    - No repeating groups
    """
    new_df = df.copy()
    for col in new_df.columns:
        # If all values are atomic, continue
        if new_df[col].apply(is_atomic).all():
            continue
        expanded_rows = []
        for _, row in new_df.iterrows():
            cell = row[col]
            if pd.isnull(cell):
                expanded_rows.append(row)
            elif isinstance(cell, (list, tuple, set)):
                for item in cell:
                    new_row = row.copy()
                    new_row[col] = item
                    expanded_rows.append(new_row)
            elif isinstance(cell, str) and (',' in cell or ';' in cell or '|' in cell):
                if ',' in cell:
                    items = [x.strip() for x in cell.split(',')]
                elif ';' in cell:
                    items = [x.strip() for x in cell.split(';')]
                else:
                    items = [x.strip() for x in cell.split('|')]
                for item in items:
                    new_row = row.copy()
                    new_row[col] = item
                    expanded_rows.append(new_row)
            else:
                expanded_rows.append(row)
        new_df = pd.DataFrame(expanded_rows)
    return new_df

# ---------- Functional Dependencies and Normal Forms ----------
def generate_functional_dependencies(df, max_lhs=3):
    columns = list(df.columns)
    fd_dict = {}
    for i in range(1, min(max_lhs + 1, len(columns))):
        for left_cols in combinations(columns, i):
            right_candidates = [col for col in columns if col not in left_cols]
            determined = []
            for right_col in right_candidates:
                grouped = df.groupby(list(left_cols))[right_col].nunique()
                if all(grouped <= 1):
                    determined.append(right_col)
            if determined:
                fd_dict[left_cols] = determined
    return fd_dict

def format_fd(fd_dict):
    formatted_fds = []
    for left, rights in fd_dict.items():
        left_str = ', '.join(left)
        right_str = ', '.join(rights)
        formatted_fds.append(f"{left_str} --> {right_str}")
    return formatted_fds

def find_candidate_keys(attributes, fds):
    all_atts = set(attributes)
    candidate_keys = []
    for i in range(1, len(attributes)+1):
        for combo in combinations(attributes, i):
            closure = set(combo)
            added = True
            while added:
                added = False
                for lhs, rhs in fds.items():
                    if set(lhs).issubset(closure):
                        for r in rhs:
                            if r not in closure:
                                closure.add(r)
                                added = True
            if closure == all_atts:
                # minimality check
                if not any(set(ck).issubset(combo) for ck in candidate_keys):
                    candidate_keys.append(combo)
    return candidate_keys

def fd_closure(attributes, fds, attrs):
    closure = set(attrs)
    added = True
    while added:
        added = False
        for lhs, rhs in fds.items():
            if set(lhs).issubset(closure):
                for r in rhs:
                    if r not in closure:
                        closure.add(r)
                        added = True
    return closure

def lossless_decomposition(original_attrs, decomposed_tables):
    for table in decomposed_tables:
        if set(table) == set(original_attrs):
            return True
    inter = set(decomposed_tables[0])
    for t in decomposed_tables[1:]:
        inter &= set(t)
    if any(set(ck).issubset(inter) for ck in combinations(original_attrs, len(inter))):
        return True
    return False

def dependency_preserved(fds, tables):
    for lhs, rhs in fds.items():
        found = False
        for table in tables:
            if set(lhs + tuple(rhs)).issubset(set(table)):
                found = True
        if not found:
            return False
    return True

def decompose_2nf(df, candidate_keys, fds):
    attrs = list(df.columns)
    tables = []
    used = set()
    for lhs, rhs in fds.items():
        is_partial = False
        for key in candidate_keys:
            if set(lhs).issubset(set(key)) and set(lhs) != set(key):
                is_partial = True
        if is_partial:
            schema = list(lhs) + rhs
            tables.append(schema)
            used.update(schema)
    remaining = [a for a in attrs if a not in used]
    if remaining:
        tables.append(remaining)
    return tables

def decompose_3nf(df, candidate_keys, fds):
    attrs = list(df.columns)
    tables = []
    used = set()
    prime_atts = set(a for ck in candidate_keys for a in ck)
    for lhs, rhs in fds.items():
        is_transitive = False
        for r in rhs:
            if r not in prime_atts and not any(set(lhs).issuperset(set(ck)) for ck in candidate_keys):
                is_transitive = True
        if is_transitive:
            schema = list(lhs) + rhs
            tables.append(schema)
            used.update(schema)
    remaining = [a for a in attrs if a not in used]
    if remaining:
        tables.append(remaining)
    return tables

def decompose_bcnf(df, candidate_keys, fds):
    attrs = list(df.columns)
    tables = []
    used = set()
    all_atts = set(attrs)
    def is_superkey(lhs):
        closure = fd_closure(attrs, fds, lhs)
        return closure == all_atts
    for lhs, rhs in fds.items():
        if not is_superkey(lhs):
            schema = list(lhs) + rhs
            tables.append(schema)
            used.update(schema)
    remaining = [a for a in attrs if a not in used]
    if remaining:
        tables.append(remaining)
    return tables

def sample_tuples(df, attrs, n=3):
    return df[list(attrs)].head(n).values.tolist()

def get_relational_schema(table_data):
    schemas = []
    for idx, tbl in enumerate(table_data, start=1):
        attrs = tbl['attrs'] if isinstance(tbl, dict) else tbl
        schema = f"R{idx}({', '.join(attrs)})"
        schemas.append({'name': f'R{idx}', 'attributes': attrs, 'schema': schema})
    return schemas

'''def get_table_relationships(schemas):
    relationships = []
    for i, s1 in enumerate(schemas):
        for j, s2 in enumerate(schemas):
            if i != j:
                common = set(s1['attributes']) & set(s2['attributes'])
                if common:
                    relationships.append({
                        'from': s1['name'],
                        'to': s2['name'],
                        'on': ', '.join(common)
                    })
    return relationships'''


##########****commited by thamid:*****###########

def get_table_relationships(schemas, ignore_attrs=None):
    if ignore_attrs is None:
        ignore_attrs = {'id', 'name'}  # Add more if needed
    relationships = []
    for i, s1 in enumerate(schemas):
        for j, s2 in enumerate(schemas):
            if i < j:  # only once, not both directions
                common = set(s1['attributes']) & set(s2['attributes']) - ignore_attrs
                if common:
                    relationships.append({
                        'from': s1['name'],
                        'to': s2['name'],
                        'on': ', '.join(common)
                    })
    return relationships

# ---------- Minimal Cover ----------
def compute_minimal_cover(fds):
    # Step 1: Split RHS
    split_fds = []
    for lhs, rhs_list in fds.items():
        for rhs in rhs_list:
            split_fds.append((set(lhs), rhs))

    # Step 2: Remove extraneous attributes from LHS
    def is_fd_valid(fd_set, test_lhs, test_rhs):
        closure = set(test_lhs)
        changed = True
        while changed:
            changed = False
            for lhs, rhs in fd_set:
                if lhs.issubset(closure) and rhs not in closure:
                    closure.add(rhs)
                    changed = True
        return test_rhs in closure

    minimized = []
    for lhs, rhs in split_fds:
        for attr in list(lhs):
            reduced_lhs = lhs - {attr}
            temp_fds = [fd for fd in split_fds if fd != (lhs, rhs)]
            if is_fd_valid(temp_fds, reduced_lhs, rhs):
                lhs = reduced_lhs
        minimized.append((lhs, rhs))

    # Step 3: Remove redundant FDs
    final_fds = []
    for lhs, rhs in minimized:
        temp = [fd for fd in minimized if fd != (lhs, rhs)]
        if not is_fd_valid(temp, lhs, rhs):
            final_fds.append((lhs, rhs))

    # Convert to dict format
    final_dict = {}
    for lhs, rhs in final_fds:
        lhs_tuple = tuple(sorted(lhs))
        final_dict.setdefault(lhs_tuple, []).append(rhs)

    return final_dict


@app.route('/')
def index():
    return render_template('index.html')

@app.route('/upload', methods=['POST'])
def upload():
    file = request.files['file']
    if not file:
        return "No file selected."
    df = clean_csv_file(file)
    unique_id = str(uuid.uuid4())
    file_path = os.path.join(TMP_FOLDER, f"{unique_id}.csv")
    df.to_csv(file_path, index=False)
    session['data_file'] = file_path
    return render_template('preview.html', tables=[df.to_html(classes='data', index=False)], title="Cleaned Data Preview")

@app.route('/functional_dependencies', methods=['GET', 'POST'])
def functional_dependencies():
    if 'data_file' not in session:
        return redirect(url_for('index'))
    df = pd.read_csv(session['data_file'])
    fds = generate_functional_dependencies(df)
    formatted_fds = format_fd(fds)
    return render_template('fd_result.html', fds=formatted_fds)

@app.route('/normalization')
def normalization():
    if 'data_file' not in session:
        return redirect(url_for('index'))
    df = pd.read_csv(session['data_file'])

    # 1NF Decomposition
    df_1nf = decompose_1nf(df)
    attributes_1nf = list(df_1nf.columns)
    table_1nf_data = [{'attrs': attributes_1nf, 'tuples': sample_tuples(df_1nf, attributes_1nf)}]

    # 2NF, 3NF, BCNF proceed as before but use df_1nf
    fds = generate_functional_dependencies(df_1nf)
    candidate_keys = find_candidate_keys(attributes_1nf, fds)

    tables_2nf = decompose_2nf(df_1nf, candidate_keys, fds)
    dep_preserve_2nf = dependency_preserved(fds, tables_2nf)
    lossless_2nf = lossless_decomposition(attributes_1nf, tables_2nf)
    table_2nf_data = []
    for t in tables_2nf:
        tuples = sample_tuples(df_1nf, t)
        table_2nf_data.append({'attrs': t, 'tuples': tuples})

    tables_3nf = []
    for t in tables_2nf:
        sub_df = df_1nf[t]
        sub_fds = generate_functional_dependencies(sub_df)
        sub_candidate_keys = find_candidate_keys(t, sub_fds)
        sub_tables = decompose_3nf(sub_df, sub_candidate_keys, sub_fds)
        if len(sub_tables) > 1:
            for st in sub_tables:
                tables_3nf.append(st)
        else:
            tables_3nf.append(t)
    dep_preserve_3nf = dependency_preserved(fds, tables_3nf)
    lossless_3nf = lossless_decomposition(attributes_1nf, tables_3nf)
    table_3nf_data = []
    for t in tables_3nf:
        tuples = sample_tuples(df_1nf, t)
        table_3nf_data.append({'attrs': t, 'tuples': tuples})

    tables_bcnf = []
    for t in tables_3nf:
        sub_df = df_1nf[t]
        sub_fds = generate_functional_dependencies(sub_df)
        sub_candidate_keys = find_candidate_keys(t, sub_fds)
        sub_tables = decompose_bcnf(sub_df, sub_candidate_keys, sub_fds)
        if len(sub_tables) > 1:
            for st in sub_tables:
                tables_bcnf.append(st)
        else:
            tables_bcnf.append(t)
    table_bcnf_data = []
    for t in tables_bcnf:
        tuples = sample_tuples(df_1nf, t)
        table_bcnf_data.append({'attrs': t, 'tuples': tuples})

    return render_template(
        'normalization_custom.html',
        table_1nf_data=table_1nf_data,
        candidate_keys=[", ".join(ck) for ck in candidate_keys],
        table_2nf_data=table_2nf_data,
        dep_preserve_2nf=dep_preserve_2nf,
        lossless_2nf=lossless_2nf,
        table_3nf_data=table_3nf_data,
        dep_preserve_3nf=dep_preserve_3nf,
        lossless_3nf=lossless_3nf,
        table_bcnf_data=table_bcnf_data,
    )

@app.route('/generate_schema', methods=['POST'])
def generate_schema():
    nf_step = request.form.get('nf_step')
    if 'data_file' not in session:
        return redirect(url_for('index'))
    df = pd.read_csv(session['data_file'])

    # Always start from 1NF
    df_1nf = decompose_1nf(df)
    fds = generate_functional_dependencies(df_1nf)
    candidate_keys = find_candidate_keys(list(df_1nf.columns), fds)

    if nf_step == '1nf':
        table_data = [{'attrs': list(df_1nf.columns)}]
    elif nf_step == '2nf':
        table_data = decompose_2nf(df_1nf, candidate_keys, fds)
    elif nf_step == '3nf':
        tables_2nf = decompose_2nf(df_1nf, candidate_keys, fds)
        table_data = []
        for t in tables_2nf:
            sub_df = df_1nf[t]
            sub_fds = generate_functional_dependencies(sub_df)
            sub_candidate_keys = find_candidate_keys(t, sub_fds)
            sub_tables = decompose_3nf(sub_df, sub_candidate_keys, sub_fds)
            table_data.extend(sub_tables if len(sub_tables) > 1 else [t])
    elif nf_step == 'bcnf':
        tables_2nf = decompose_2nf(df_1nf, candidate_keys, fds)
        tables_3nf = []
        for t in tables_2nf:
            sub_df = df_1nf[t]
            sub_fds = generate_functional_dependencies(sub_df)
            sub_candidate_keys = find_candidate_keys(t, sub_fds)
            sub_tables = decompose_3nf(sub_df, sub_candidate_keys, sub_fds)
            tables_3nf.extend(sub_tables if len(sub_tables) > 1 else [t])
        table_data = []
        for t in tables_3nf:
            sub_df = df_1nf[t]
            sub_fds = generate_functional_dependencies(sub_df)
            sub_candidate_keys = find_candidate_keys(t, sub_fds)
            sub_tables = decompose_bcnf(sub_df, sub_candidate_keys, sub_fds)
            table_data.extend(sub_tables if len(sub_tables) > 1 else [t])
    else:
        return "Invalid normalization step.", 400

    table_data_formatted = [{'attrs': t if isinstance(t, list) else t['attrs']} for t in table_data]
    schemas = get_relational_schema(table_data_formatted)
    relationships = get_table_relationships(schemas)

    return render_template('relational_schema.html', schemas=schemas, relationships=relationships, nf_step=nf_step.upper())

@app.route('/generate_er_diagram', methods=['POST'])
def generate_er_diagram():
    schemas = json.loads(request.form['schemas'])
    relationships = json.loads(request.form['relationships'])

    dot = graphviz.Digraph(format='png')
    dot.attr(rankdir='LR')

    # Add entity nodes
    for s in schemas:
        dot.node(s['name'], f"{s['name']}\\n({', '.join(s['attributes'])})", shape='box', style='filled', fillcolor='#e3f2fd')

    # Add relationships as edges
    for rel in relationships:
        dot.edge(rel['from'], rel['to'], label=f"on {rel['on']}")

    # Render to PNG and encode to base64 for embedding in HTML
    img_bytes = dot.pipe(format='png')
    img_base64 = base64.b64encode(img_bytes).decode('utf-8')

    return render_template('er_diagram.html', img_base64=img_base64)

if __name__ == '__main__':
    app.run(debug=True)
