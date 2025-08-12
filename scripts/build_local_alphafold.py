# build_local_alphafold.py
from gmn.fetch import AlphaFoldDownloader
from gmn.paths import ALPHAFOLD_DIR
from gmn.pdb_utils import download_alphafold, pdb_to_graph
from gmn.protein_embedding import ProteinEmbedding
from gmn.logger_setup import get_logger

log = get_logger()

log.info("Building AlphaFold database")
dd = AlphaFoldDownloader()
dd.build_full_alphafold_db()
log.info("Done building AlphaFold database")
