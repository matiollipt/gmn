# Technical Documentation for `fetch.py`

## 1. Overview of Purpose and Functionality

The `fetch.py` script serves as a tool for downloading and pre-processing protein-protein interaction (PPI) data from Figshare, specifically targeting the Bernett et al. 2024 gold-standard PPI splits [1]. The script is designed to automate the retrieval and initial processing of this biological dataset, making it easier for researchers to work with PPI data in their workflows.

Key functionalities include:

- Downloading datasets from Figshare's API
- Handling file existence checks to avoid redundant downloads
- Pre-processing data by removing obsolete accessions (e.g., outdated SwissProt entries)

## 2. Detailed Explanation of Implementation Approach

### Class Structure

The script implements a class `PPIDataDownloader` with the following key methods:

1. **Initialization**: Sets up the output directory and initializes necessary variables.

   ```python
   def __init__(self, outdir: Path = RAW_DATA_DIR):
       self.outdir = Path(outdir)
       self.outdir.mkdir(parents=True, exist_ok=True)
       self.data = defaultdict(dict)
   ```

2. **Main Download Function**: Downloads the specified dataset version from Figshare.

   ```python
   def download_gsppi_dataset(
       self, article_id: int = 21591618, version: int = 3
   ) -> None:
       meta = requests.get(
           f"{self.BASE_URL}/articles/{article_id}/versions/{version}"
       ).json()
       for f in meta["files"]:
           fp = self.outdir / f["name"]
           if fp.exists():
               log.info(f"{fp.name} already present – skip")
               continue
           log.info(f"→ Download {fp.name}")
           r = requests.get(f["download_url"], stream=True)
           r.raise_for_status()
           with open(fp, "wb") as w:
               for chunk in r.iter_content(8192):
                   w.write(chunk)
   ```

3. **Helper Function**: Removes obsolete entries from the dataset.

   ```python
   def _drop_obsolete(self, df: pd.DataFrame) -> pd.DataFrame:
       # Implementation details...
   ```

### Key Technologies and Tools Used

- **Requests Library**: For making HTTP requests to Figshare's API.
- **Biopython (Bio)**: For handling biological sequence data if needed.
- **Pandas**: For data manipulation and filtering obsolete entries.
- **FTplib**: For interacting with FTP servers to fetch obsolete accession lists.

## 3. Key Interfaces and Integration Points

### Main Interface

The primary interface is the `download_gsppi_dataset` method, which provides a simple way to download PPI datasets by specifying an article ID and version:

```python
class PPIDataDownloader:
    def download_gsppi_dataset(
        self, article_id: int = 21591618, version: int = 3
    ) -> None:
        # Implementation details...
```

### Integration Points

- **Figshare API**: The script integrates with Figshare's REST API to fetch metadata about files and their download URLs.
- **Local Filesystem**: It writes downloaded files to a specified directory (`outdir`), which can be customized at initialization.

## 4. Usage Examples with Code Snippets

### Example 1: Basic Usage

```python
from .paths import RAW_DATA_DIR
from .fetch import PPIDataDownloader

# Initialize the downloader with default output directory
downloader = PPIDataDownloader()

# Download the dataset (default article_id=21591618, version=3)
downloader.download_gsppi_dataset()
```

### Example 2: Custom Output Directory

```python
import os
from pathlib import Path

custom_outdir = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
downloader = PPIDataDownloader(outdir=custom_outdir)
downloader.download_gsppi_dataset()
```

## 5. Important Considerations and Edge Cases

### Caveats

- **API Rate Limits**: Repeated downloads may trigger Figshare's API rate limits.
- **Obsolete Accessions**: The script uses a list of obsolete SwissProt accessions obtained via FTP, which may need periodic updates [1].
- **File Integrity**: The script does not verify the checksum or size of downloaded files beyond checking for their existence.

### Error Handling

- HTTP errors during download are raised as exceptions using `r.raise_for_status()`.
- Obsolete file handling uses simple string matching, which may miss edge cases in accession formats.

## 6. Performance Implications

- **Efficiency**: The script uses streaming (`stream=True` in requests.get) to handle potentially large files without loading the entire file into memory at once.
- **Parallelism**: Currently single-threaded; consider parallelizing downloads for multiple datasets or versions if performance is a bottleneck.
- **Caching**: Downloads are skipped for already existing files, reducing redundant work.

# Technical Documentation for `fetch.py`

## 1. Overview of Purpose and Functionality

The `fetch.py` script serves as a tool for downloading and pre-processing protein-protein interaction (PPI) data from Figshare, specifically targeting the Bernett et al. 2024 gold-standard PPI splits [1]. The script is designed to automate the retrieval and initial processing of this biological dataset, making it easier for researchers to work with PPI data in their workflows.

Key functionalities include:

- Downloading datasets from Figshare's API
- Handling file existence checks to avoid redundant downloads
- Pre-processing data by removing obsolete accessions (e.g., outdated SwissProt entries)

## 2. Detailed Explanation of Implementation Approach

### Class Structure

The script implements a class `PPIDataDownloader` with the following key methods:

1. **Initialization**: Sets up the output directory and initializes necessary variables.

   ```python
   def __init__(self, outdir: Path = RAW_DATA_DIR):
       self.outdir = Path(outdir)
       self.outdir.mkdir(parents=True, exist_ok=True)
       self.data = defaultdict(dict)
   ```

2. **Main Download Function**: Downloads the specified dataset version from Figshare.

   ```python
   def download_gsppi_dataset(
       self, article_id: int = 21591618, version: int = 3
   ) -> None:
       meta = requests.get(
           f"{self.BASE_URL}/articles/{article_id}/versions/{version}"
       ).json()
       for f in meta["files"]:
           fp = self.outdir / f["name"]
           if fp.exists():
               log.info(f"{fp.name} already present – skip")
               continue
           log.info(f"→ Download {fp.name}")
           r = requests.get(f["download_url"], stream=True)
           r.raise_for_status()
           with open(fp, "wb") as w:
               for chunk in r.iter_content(8192):
                   w.write(chunk)
   ```

3. **Helper Function**: Removes obsolete entries from the dataset.

   ```python
   def _drop_obsolete(self, df: pd.DataFrame) -> pd.DataFrame:
       # Implementation details...
   ```

### Key Technologies and Tools Used

- **Requests Library**: For making HTTP requests to Figshare's API.
- **Biopython (Bio)**: For handling biological sequence data if needed.
- **Pandas**: For data manipulation and filtering obsolete entries.
- **FTplib**: For interacting with FTP servers to fetch obsolete accession lists.

## 3. Key Interfaces and Integration Points

### Main Interface

The primary interface is the `download_gsppi_dataset` method, which provides a simple way to download PPI datasets by specifying an article ID and version:

```python
class PPIDataDownloader:
    def download_gsppi_dataset(
        self, article_id: int = 21591618, version: int = 3
    ) -> None:
        # Implementation details...
```

### Integration Points

- **Figshare API**: The script integrates with Figshare's REST API to fetch metadata about files and their download URLs.
- **Local Filesystem**: It writes downloaded files to a specified directory (`outdir`), which can be customized at initialization.

## 4. Usage Examples with Code Snippets

### Example 1: Basic Usage

```python
from .paths import RAW_DATA_DIR
from .fetch import PPIDataDownloader

# Initialize the downloader with default output directory
downloader = PPIDataDownloader()

# Download the dataset (default article_id=21591618, version=3)
downloader.download_gsppi_dataset()
```

### Example 2: Custom Output Directory

```python
import os
from pathlib import Path

custom_outdir = Path(os.getenv("RAW_DATA_DIR", "data/raw"))
downloader = PPIDataDownloader(outdir=custom_outdir)
downloader.download_gsppi_dataset()
```

## 5. Important Considerations and Edge Cases

### Caveats

- **API Rate Limits**: Repeated downloads may trigger Figshare's API rate limits.
- **Obsolete Accessions**: The script uses a list of obsolete SwissProt accessions obtained via FTP, which may need periodic updates [1].
- **File Integrity**: The script does not verify the checksum or size of downloaded files beyond checking for their existence.

### Error Handling

- HTTP errors during download are raised as exceptions using `r.raise_for_status()`.
- Obsolete file handling uses simple string matching, which may miss edge cases in accession formats.

## 6. Performance Implications

- **Efficiency**: The script uses streaming (`stream=True` in requests.get) to handle potentially large files without loading the entire file into memory at once.
- **Parallelism**: Currently single-threaded; consider parallelizing downloads for multiple datasets or versions if performance is a bottleneck.
- **Caching**: Downloads are skipped for already existing files, reducing redundant work.

---

This documentation provides a comprehensive overview of `fetch.py`, enabling developers to understand its functionality, integrate it into their workflows, and extend or modify it as needed.
