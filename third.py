import streamlit as st
import joblib as jb
import numpy as np
model=jb.load('DiabetesClassifier.pkl')
st.set_page_config(page_title="Diabetes Detection App", layout="wide")
st.title("🌾 DIABETES DETECTION APP")
import streamlit as st
import zipfile
import os
import io
import sys
import subprocess
from pathlib import Path
from typing import List, Optional
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import numpy as np
try:
    import altair as alt
    ALT_AVAILABLE = True
except Exception:
    ALT_AVAILABLE = False

# ---------------- App config ----------------
st.set_page_config(page_title='Advanced diabetes detection', layout="wide", initial_sidebar_state="expanded")

# ---------------- Helpers ----------------

def list_zip_contents(zip_path: str) -> List[str]:
    with zipfile.ZipFile(zip_path, 'r') as z:
        return z.namelist()


def read_from_zip(zip_path: str, member: str) -> bytes:
    with zipfile.ZipFile(zip_path, 'r') as z:
        return z.read(member)


def safe_execute_script(script_path: str, args: List[str] = None, timeout: int = 30):
    """Run a python script in a subprocess and capture output. Returns (returncode, stdout, stderr)."""
    args = args or []
    cmd = [sys.executable, script_path] + args
    try:
        completed = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return completed.returncode, completed.stdout, completed.stderr
    except subprocess.TimeoutExpired as e:
        return -1, e.stdout or "", f"Timeout after {timeout}s"
    except Exception as e:
        return -2, "", str(e)


def infer_separator_from_name(name: str) -> str:
    if name.endswith('.tsv'):
        return '	'
    return ','

# ---------------- UI ----------------

st.title("🚀 Advanced diabetes detection apk & Runner")
st.markdown("A powerful interface to inspect ZIPs, folders, preview files, run scripts, visualize data, and test ML models." 
    "**Safety warning:** Running scripts or loading pickles from untrusted sources can be dangerous. Only use files you trust."
)

# Sidebar: source selection
st.sidebar.header("Source")
source = st.sidebar.radio("Choose a source:", ["Upload ZIP", "Local ZIP path", "Local folder path"]) 

uploaded_zip = None
local_zip_path = None
local_folder_path = None

if source == 'Upload ZIP':
    uploaded_file = st.sidebar.file_uploader('Upload a ZIP file', type=['zip'])
    if uploaded_file is not None:
        tmp_path = Path('uploaded_streamlit.zip')
        tmp_path.write_bytes(uploaded_file.getvalue())
        uploaded_zip = str(tmp_path)

elif source == 'Local ZIP path':
    local_zip = st.sidebar.text_input('Local ZIP path', value='/mnt/data/5b420e80-3899-4636-9c8e-827e27e83b8a.zip')
    if local_zip and Path(local_zip).exists():
        uploaded_zip = local_zip

else:
    local_folder_path = st.sidebar.text_input('Local folder path', value='.')

st.sidebar.markdown('---')
st.sidebar.subheader('Utilities')
show_hidden = st.sidebar.checkbox('Show hidden files', value=False)
extract_to = st.sidebar.text_input('Extract ZIP to (relative)', value='extracted')

# Layout columns
left, right = st.columns([1, 2])

with left:
    st.subheader('Files / Archive')
    if uploaded_zip:
        st.caption(f'Browsing ZIP: {uploaded_zip}')
        try:
            members = list_zip_contents(uploaded_zip)
            filtered = [m for m in members if show_hidden or not Path(m).name.startswith('.')]
            selected = st.selectbox('Files inside ZIP', options=[''] + sorted(filtered))
        except Exception as e:
            st.error(f'Failed to read ZIP: {e}')
            selected = None
    else:
        base = Path(local_folder_path or '.')
        try:
            files = [str(p.relative_to(base)) for p in base.rglob('*') if p.is_file() and (show_hidden or not p.name.startswith('.'))]
            selected = st.selectbox('Files in folder', options=[''] + sorted(files))
        except Exception as e:
            st.error(f'Failed to list folder: {e}')
            selected = None

    st.markdown('---')
    st.info('Hints: Upload or point to a local path. Select a file to preview and act on it.')

with right:
    st.subheader('Preview & Actions')
    if not selected:
        st.info('No file selected — choose one from the left panel')
    else:
        st.markdown(f'**Selected:** `{selected}`')
        ext = Path(selected).suffix.lower()

        # Read content
        try:
            if uploaded_zip:
                raw = read_from_zip(uploaded_zip, selected)
                file_bytes = raw
                file_path = None
            else:
                file_path = Path(local_folder_path or '.') / selected
                file_bytes = Path(file_path).read_bytes()
        except Exception as e:
            st.error(f'Could not read file: {e}')
            file_bytes = None
            file_path = None

        if file_bytes is not None:
            if ext in ['.py', '.txt', '.md', '.json']:
                try:
                    text = file_bytes.decode('utf-8')
                except Exception:
                    text = file_bytes.decode('latin-1', errors='ignore')
                st.subheader('Code / Text')
                st.code(text, language='python' if ext == '.py' else None)

                cols = st.columns([1,1,1])
                if cols[0].button('Download'):
                    st.download_button('Download file', data=file_bytes, file_name=Path(selected).name)
                if file_path and cols[1].button('Run this script'):
                    with st.spinner('Running script...'):
                        ret, out, err = safe_execute_script(str(file_path), timeout=60)
                    st.text_area('STDOUT', value=out, height=200)
                    st.text_area('STDERR', value=err, height=200)
                    st.success(f'Return code: {ret}')
                if cols[2].button('Copy to workspace'):
                    target = Path('workspace')
                    target.mkdir(exist_ok=True)
                    dest = target / Path(selected).name
                    dest.write_bytes(file_bytes)
                    st.success(f'Copied to {dest}')

            elif ext in ['.csv', '.tsv', '.xlsx']:
                st.subheader('Tabular Data')
                try:
                    if ext in ['.csv', '.tsv']:
                        sep = infer_separator_from_name(selected)
                        df = pd.read_csv(io.BytesIO(file_bytes), sep=sep)
                    else:
                        df = pd.read_excel(io.BytesIO(file_bytes))

                    with st.expander('Show dataframe (first 500 rows)'):
                        st.dataframe(df.head(500))

                    numeric = df.select_dtypes(include=[np.number])
                    if numeric.shape[1] > 0:
                        st.markdown('**Quick visualizations**')
                        col1, col2 = st.columns(2)
                        xcol = col1.selectbox('X', options=numeric.columns.tolist())
                        ycol = col2.selectbox('Y', options=numeric.columns.tolist(), index=min(1, numeric.shape[1]-1))

                        if st.button('Plot scatter'):
                            fig, ax = plt.subplots()
                            ax.scatter(df[xcol], df[ycol])
                            ax.set_xlabel(xcol)
                            ax.set_ylabel(ycol)
                            st.pyplot(fig)

                        if ALT_AVAILABLE and st.button('Show Altair histogram'):
                            chart = alt.Chart(df).mark_bar().encode(x=alt.X(xcol, bin=True), y='count()')
                            st.altair_chart(chart, use_container_width=True)
                    else:
                        st.info('No numeric columns detected for quick visualizations.')

                    if st.button('Download as CSV'):
                        out_csv = df.to_csv(index=False).encode('utf-8')
                        st.download_button('Download CSV', data=out_csv, file_name=Path(selected).stem + '_export.csv')

                except Exception as e:
                    st.error(f'Failed to read table: {e}')

            elif ext in ['.png', '.jpg', '.jpeg', '.gif', '.bmp']:
                st.subheader('Image')
                st.image(file_bytes, use_column_width=True)
                if st.button('Download image'):
                    st.download_button('Download', data=file_bytes, file_name=Path(selected).name)

            elif ext in ['.pkl', '.joblib']:
                st.subheader('Pickle / Model')
                st.warning('Loading pickles can be unsafe. Proceed only for trusted files.')
                if st.button('Attempt to load object'):
                    try:
                        obj = joblib.load(io.BytesIO(file_bytes))
                        st.success(f'Loaded object of type: {type(obj)}')
                        # quick sklearn interface
                        try:
                            from sklearn.base import BaseEstimator
                            if isinstance(obj, BaseEstimator):
                                st.info('Detected scikit-learn estimator — quick prediction panel')
                                n = getattr(obj, 'n_features_in_', None) or st.number_input('Number of features', min_value=1, value=1)
                                inputs = [st.number_input(f'feature_{i}', value=0.0) for i in range(int(n))]
                                if st.button('Predict'):
                                    pred = obj.predict([inputs])
                                    st.write('Prediction:')
                                    st.write(pred)
                        except Exception:
                            st.write('Loaded object but no quick UI available.')
                    except Exception as e:
                        st.error(f'Failed to load: {e}')

            else:
                st.subheader('Binary / Other')
                st.write('File type not recognized for special preview. You can download it.')
                st.download_button('Download file', data=file_bytes, file_name=Path(selected).name)

# Utilities section
st.markdown('---')
with st.expander('Utilities & Batch operations'):
    if uploaded_zip:
        if st.button('Extract ZIP here'):
            try:
                dest = Path(extract_to)
                dest.mkdir(parents=True, exist_ok=True)
                with zipfile.ZipFile(uploaded_zip, 'r') as z:
                    z.extractall(dest)
                st.success(f'Extracted to {dest.resolve()}')
            except Exception as e:
                st.error(f'Extraction failed: {e}')

    if st.button('Generate requirements_guess.txt'):
        imports = set()
        search_paths = [Path('workspace')] + ([Path(extract_to)] if Path(extract_to).exists() else []) + [Path('.')]
        for sp in search_paths:
            for p in sp.rglob('*.py'):
                try:
                    txt = p.read_text(encoding='utf-8', errors='ignore')
                    for line in txt.splitlines():
                        line = line.strip()
                        if line.startswith('import '):
                            part = line.split()[1].split('.')[0]
                            imports.add(part)
                        elif line.startswith('from '):
                            part = line.split()[1].split('.')[0]
                            imports.add(part)
                except Exception:
                    pass
        content = ''.join(sorted(imports))
        Path('requirements_guess.txt').write_text(content)
        st.success('requirements_guess.txt written')
        st.code(content or '# No imports found')

st.sidebar.markdown('---')
st.sidebar.write('Save this file as streamlit_app.py and run:')
st.sidebar.code('pip install streamlit pandas joblib matplotlib numpy altair (optional)streamlit run streamlit_app.py')

# Footer
st.markdown('---')
st.caption('Built with ❤️ — modify freely for your project needs.')