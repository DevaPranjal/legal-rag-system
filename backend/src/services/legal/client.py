"""Client for fetching legal documents from CourtListener API."""

import asyncio
import logging
import time
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import urlparse

import httpx
from src.config import LegalClientSettings
from src.exceptions import LegalAPIException, LegalAPITimeoutError, LegalParseError, PDFDownloadException, PDFDownloadTimeoutError
from src.schemas.legal.document import LegalDocumentMetadata

logger = logging.getLogger(__name__)


class LegalClient:
    """Client for fetching legal documents from CourtListener API."""

    def __init__(self, settings: LegalClientSettings):
        self._settings = settings
        self._last_request_time: Optional[float] = None
        self._cache_dir = Path(settings.document_cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    @property
    def base_url(self) -> str:
        return self._settings.base_url

    @property
    def rate_limit_delay(self) -> float:
        return self._settings.rate_limit_delay

    @property
    def timeout_seconds(self) -> int:
        return self._settings.timeout_seconds

    @property
    def max_results(self) -> int:
        return self._settings.max_results

    def _get_headers(self) -> Dict[str, str]:
        """Get request headers with optional API token."""
        headers = {
            "Content-Type": "application/json",
        }
        if self._settings.api_token:
            headers["Authorization"] = f"Token {self._settings.api_token}"
        return headers

    def _get_download_headers(self, target_url: str) -> Dict[str, str]:
        """Get browser-like headers for downloading documents from court websites.

        Many court websites (e.g. courts.michigan.gov, search.txcourts.gov)
        block requests that lack standard browser headers, returning 403
        Forbidden. These headers mimic a real browser to avoid being rejected
        by bot-detection filters. A dynamic Referer header matching the target
        URL's origin is included to bypass hotlink protection.
        
        If the target URL is from CourtListener, we also include the API token
        if available, as they require authentication for downloading PDFs.
        """
        parsed = urlparse(target_url)
        origin = f"{parsed.scheme}://{parsed.netloc}"

        headers = {
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/131.0.0.0 Safari/537.36"
            ),
            "Accept": "application/pdf,application/octet-stream,*/*",
            "Accept-Language": "en-US,en;q=0.9",
            "Connection": "keep-alive",
            "Referer": f"{origin}/"
        }
        
        if "courtlistener.com" in target_url and self._settings.api_token:
            headers["Authorization"] = f"Token {self._settings.api_token}"
            
        return headers

    async def _rate_limit(self):
        """Apply rate limiting between requests."""
        if self._last_request_time is not None:
            time_since_last = time.time() - self._last_request_time
            if time_since_last < self.rate_limit_delay:
                sleep_time = self.rate_limit_delay - time_since_last
                await asyncio.sleep(sleep_time)
        self._last_request_time = time.time()

    async def fetch_opinions(
        self,
        max_results: Optional[int] = None,
        date_after: Optional[str] = None,
        date_before: Optional[str] = None,
        court: Optional[str] = None,
        type_filter: Optional[str] = None,
    ) -> List[LegalDocumentMetadata]:
        """
        Fetch court opinions from CourtListener.

        Args:
            max_results: Maximum number of opinions to fetch
            date_after: Fetch opinions filed after this date (YYYY-MM-DD)
            date_before: Fetch opinions filed before this date (YYYY-MM-DD)
            court: Court identifier filter (e.g., 'scotus', 'ca9')
            type_filter: Opinion type filter

        Returns:
            List of LegalDocumentMetadata objects
        """
        if max_results is None:
            max_results = self.max_results

        # Build query parameters
        params: Dict[str, str] = {
            "format": "json",
            "page_size": str(min(max_results, 100)),
            "order_by": "-date_created",
        }

        if date_after:
            params["date_created__gte"] = date_after
        if date_before:
            params["date_created__lte"] = date_before
        if court:
            params["cluster__docket__court__id"] = court
        if type_filter:
            params["type"] = type_filter

        url = f"{self.base_url}/opinions/"

        try:
            logger.info(f"Fetching up to {max_results} opinions from CourtListener")
            await self._rate_limit()

            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.get(url, params=params, headers=self._get_headers())
                response.raise_for_status()
                data = response.json()

            documents = await self._parse_opinions_response(data)
            logger.info(f"Fetched {len(documents)} opinions")
            return documents[:max_results]

        except httpx.TimeoutException as e:
            logger.error(f"CourtListener API timeout: {e}")
            raise LegalAPITimeoutError(f"CourtListener API request timed out: {e}")
        except httpx.HTTPStatusError as e:
            logger.error(f"CourtListener API HTTP error: {e}")
            raise LegalAPIException(f"CourtListener API returned error {e.response.status_code}: {e}")
        except Exception as e:
            logger.error(f"Failed to fetch opinions: {e}")
            raise LegalAPIException(f"Unexpected error fetching opinions: {e}")

    async def fetch_opinion_by_id(self, opinion_id: str) -> Optional[LegalDocumentMetadata]:
        """Fetch a specific opinion by its CourtListener ID."""
        url = f"{self.base_url}/opinions/{opinion_id}/"

        try:
            await self._rate_limit()

            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.get(url, params={"format": "json"}, headers=self._get_headers())
                response.raise_for_status()
                data = response.json()

            cluster_details = None
            cluster_url = data.get("cluster", "")
            if cluster_url:
                try:
                    cluster_id = int(cluster_url.rstrip("/").split("/")[-1])
                    cluster_details = await self.fetch_cluster_details(cluster_id)
                except (ValueError, IndexError):
                    pass

            return self._parse_single_opinion(data, cluster_details)

        except httpx.TimeoutException as e:
            raise LegalAPITimeoutError(f"Timeout fetching opinion {opinion_id}: {e}")
        except httpx.HTTPStatusError as e:
            if e.response.status_code == 404:
                logger.warning(f"Opinion {opinion_id} not found")
                return None
            raise LegalAPIException(f"Error fetching opinion {opinion_id}: {e}")
        except Exception as e:
            raise LegalAPIException(f"Unexpected error fetching opinion {opinion_id}: {e}")

    async def fetch_cluster_details(self, cluster_id: int) -> Optional[Dict]:
        """Fetch opinion cluster details (case metadata)."""
        url = f"{self.base_url}/clusters/{cluster_id}/"

        try:
            await self._rate_limit()

            async with httpx.AsyncClient(timeout=self.timeout_seconds) as client:
                response = await client.get(url, params={"format": "json"}, headers=self._get_headers())
                response.raise_for_status()
                return response.json()

        except Exception as e:
            logger.error(f"Failed to fetch cluster {cluster_id}: {e}")
            return None

    async def _parse_opinions_response(self, data: Dict) -> List[LegalDocumentMetadata]:
        """Parse CourtListener API response into LegalDocumentMetadata objects."""
        results = data.get("results", [])
        documents = []

        for item in results:
            cluster_details = None
            cluster_url = item.get("cluster", "")
            if cluster_url:
                try:
                    cluster_id = int(cluster_url.rstrip("/").split("/")[-1])
                    cluster_details = await self.fetch_cluster_details(cluster_id)
                except (ValueError, IndexError):
                    pass

            doc = self._parse_single_opinion(item, cluster_details)
            if doc:
                documents.append(doc)

        return documents

    def _parse_single_opinion(self, item: Dict, cluster_details: Optional[Dict] = None) -> Optional[LegalDocumentMetadata]:
        """Parse a single opinion entry."""
        try:
            opinion_id = str(item.get("id", ""))
            if not opinion_id:
                return None

            # Extract text content
            plain_text = item.get("plain_text", "")
            html_text = item.get("html_with_citations", "") or item.get("html", "")

            # Build download URL if available - Prefer CourtListener RECAP copy
            local_path = item.get("local_path")
            if local_path:
                path_str = local_path if local_path.startswith("/") else f"/{local_path}"
                download_url = f"https://www.courtlistener.com{path_str}"
                logger.info(f"Using CourtListener archived PDF for opinion {opinion_id}")
            else:
                download_url = item.get("download_url", "")
                
            # Extract cluster info for case name
            cluster_url = item.get("cluster", "")
            cluster_id = None
            if cluster_url:
                try:
                    cluster_id = int(cluster_url.rstrip("/").split("/")[-1])
                except (ValueError, IndexError):
                    pass

            # Basic metadata from opinion
            title = f"Opinion #{opinion_id}"
            case_name = cluster_details.get("case_name") if cluster_details else None
            absolute_url = item.get("absolute_url", "")
            
            if case_name:
                title = case_name
            elif absolute_url:
                parts = [p for p in absolute_url.split("/") if p]
                if len(parts) >= 3 and parts[0] == "opinion":
                    title = parts[2].replace("-", " ").title()
            elif cluster_id:
                title = f"Opinion #{opinion_id} (Cluster {cluster_id})"

            source_url = f"https://www.courtlistener.com{absolute_url}"

            return LegalDocumentMetadata(
                document_id=f"cl-opinion-{opinion_id}",
                title=title,
                document_type="court_opinion",
                jurisdiction=None,
                court=None,
                date_filed=item.get("date_created", ""),
                summary=plain_text[:500] if plain_text else None,
                full_text=plain_text if plain_text else None,
                source_url=source_url,
                download_url=download_url if download_url else None,
            )

        except Exception as e:
            logger.error(f"Failed to parse opinion: {e}")
            return None

    async def download_document(
        self, url: str, document_id: str, force_download: bool = False
    ) -> Optional[Path]:
        """
        Download a legal document to local cache.

        Args:
            url: URL to download from
            document_id: Document identifier for filename
            force_download: Force re-download even if cached

        Returns:
            Path to downloaded file or None if download failed
        """
        if not url:
            logger.error(f"No download URL for document {document_id}")
            return None

        safe_filename = document_id.replace("/", "_").replace(":", "_") + ".pdf"
        file_path = self._cache_dir / safe_filename

        # Return cached file if exists
        if file_path.exists() and not force_download:
            logger.info(f"Using cached document: {file_path.name}")
            return file_path

        # Download with retry
        if await self._download_with_retry(url, file_path):
            return file_path
        return None

    async def _download_with_retry(self, url: str, path: Path, max_retries: Optional[int] = None) -> bool:
        """Download a file with retry logic."""
        if max_retries is None:
            max_retries = self._settings.download_max_retries

        logger.info(f"Downloading document from {url}")
        await asyncio.sleep(self.rate_limit_delay)

        for attempt in range(max_retries):
            try:
                async with httpx.AsyncClient(timeout=float(self.timeout_seconds), follow_redirects=True) as client:
                    download_headers = self._get_download_headers(url)
                    logger.info(f"Using download headers: {download_headers}")
                    async with client.stream("GET", url, headers=download_headers) as response:
                        if response.status_code == 202:
                            raise PDFDownloadException(f"Document is queued for processing on CourtListener (202 Accepted): {url}")
                            
                        response.raise_for_status()
                        with open(path, "wb") as f:
                            async for chunk in response.aiter_bytes():
                                f.write(chunk)
                logger.info(f"Successfully downloaded to {path.name}")
                return True

            except httpx.TimeoutException as e:
                if attempt < max_retries - 1:
                    wait_time = self._settings.download_retry_delay_base * (attempt + 1)
                    logger.warning(f"Download timeout (attempt {attempt + 1}/{max_retries}): {e}")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"Download failed after {max_retries} attempts: {e}")
                    raise PDFDownloadTimeoutError(f"Download timed out after {max_retries} attempts: {e}")
            except httpx.HTTPError as e:
                if attempt < max_retries - 1:
                    wait_time = self._settings.download_retry_delay_base * (attempt + 1)
                    logger.warning(f"Download failed (attempt {attempt + 1}/{max_retries}): {e}")
                    await asyncio.sleep(wait_time)
                else:
                    logger.error(f"Failed after {max_retries} attempts: {e}")
                    raise PDFDownloadException(f"Download failed after {max_retries} attempts: {e}")
            except Exception as e:
                logger.error(f"Unexpected download error: {e}")
                raise PDFDownloadException(f"Unexpected download error: {e}")

        if path.exists():
            path.unlink()
        return False
