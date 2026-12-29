"""The current page as markdown, for Fara's `read_page_answer_question`.

A synchronous port of microsoft/fara's WebpageTextUtilsPlaywright.get_page_markdown
(src/fara/environments/playwright/webpage_text_utils.py @ a675d6d), which
Fara15Agent reads the page with: HTML through MarkItDown, PDFs through the
browser's text layer or, if that yields 100 characters or fewer, MarkItDown on the
downloaded file. Needs `markitdown` (`pip install 'markitdown[pdf]'`).
"""

import io
import logging
import os
import tempfile

logger = logging.getLogger(__name__)

_converter = None

_IS_PDF_JS = """() => {
    if (document.contentType === 'application/pdf') return true;
    if (document.querySelector('embed[type="application/pdf"]') ||
        document.querySelector('object[type="application/pdf"]')) return true;
    if (window.PDFViewerApplication || document.querySelector('#viewer.pdfViewer')) return true;
    return false;
}"""

_PDF_TEXT_JS = """() => {
    if (window.PDFViewerApplication) {
        const textContent = document.querySelectorAll('.textLayer div');
        if (textContent.length > 0) {
            return Array.from(textContent).map(div => div.textContent).join('\\n');
        }
    }
    const textElements = Array.from(document.querySelectorAll('p, span, div'))
        .filter(el => {
            const style = window.getComputedStyle(el);
            return style.display !== 'none' &&
                   style.visibility !== 'hidden' &&
                   el.textContent.trim() !== '';
        });
    return textElements.map(el => el.textContent).join('\\n');
}"""


def _markitdown():
    global _converter
    if _converter is None:
        from markitdown import MarkItDown

        _converter = MarkItDown()
    return _converter


def _is_pdf(page) -> bool:
    if page.url.lower().endswith(".pdf"):
        return True
    return bool(page.evaluate(_IS_PDF_JS))


def _pdf_markdown(page) -> str:
    try:
        text = page.evaluate(_PDF_TEXT_JS)
        if text and len(text) > 100:
            return text
        body = page.context.request.get(page.url).body()
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(body)
            path = f.name
        try:
            return _markitdown().convert(path).text_content
        finally:
            os.unlink(path)
    except Exception as e:  # noqa: BLE001 - same fallback text as the reference
        logger.error("Error extracting PDF content: %s", e)
        return f"Error extracting PDF content: {e}"


def get_page_markdown(page) -> str:
    """Markdown of a Playwright (sync API) page."""
    if _is_pdf(page):
        return _pdf_markdown(page)
    html = page.evaluate("document.documentElement.outerHTML;")
    res = _markitdown().convert_stream(io.BytesIO(html.encode("utf-8")), file_extension=".html", url=page.url)
    return res.text_content
