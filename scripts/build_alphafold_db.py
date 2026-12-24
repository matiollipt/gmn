# %%
import pandas as pd
import torch
from tqdm import tqdm

from gmn.paths import RAW_DATA_DIR, PROCESSED_DATA_DIR, ALPHAFOLD_DIR, GRAPHLET_DIR
from gmn.pdb_utils import download_alphafold, pdb_to_graph
from gmn.protein_embedding import ProteinEmbedding

MAX_LEN = 1500


def _load_csv(s: str) -> pd.DataFrame:
    p = PROCESSED_DATA_DIR / f"{s}.csv"
    if not p.exists():
        p = RAW_DATA_DIR / f"{s}.csv"
    return pd.read_csv(p)


def main(max_len: int = MAX_LEN):
    dfs = [_load_csv(s) for s in ["train", "val", "test"]]
    all_df = pd.concat(dfs, ignore_index=True)
    ids = set(all_df.InteractorA) | set(all_df.InteractorB)
    keep = set()
    pdb_dir = ALPHAFOLD_DIR
    for pid in tqdm(sorted(ids), desc="PDB"):
        try:
            fp = download_alphafold(pid, pdb_dir)
            g = pdb_to_graph(fp)
            if g.num_nodes > max_len:
                continue
            torch.save(g, GRAPHLET_DIR / f"{pid}.pt")
            keep.add(pid)
        except Exception:
            continue
    for name, df in zip(["train", "val", "test"], dfs):
        df = df[df.InteractorA.isin(keep) & df.InteractorB.isin(keep)]
        df.to_csv(PROCESSED_DATA_DIR / f"{name}_filtered.csv", index=False)
    emb = ProteinEmbedding(device="auto", allow_download=True)
    emb.embed_dataframe(pd.concat(dfs), per_residue=False)


if __name__ == "__main__":
    main()
