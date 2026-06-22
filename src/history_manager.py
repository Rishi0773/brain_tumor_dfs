import csv
import logging
from pathlib import Path
from typing import Optional
logger = logging.getLogger('BrainTumorDFS.history')
HISTORY_COLUMNS = ['timestamp', 'image_name', 'image_path', 'tumor_detected', 'tumor_type', 'severity', 'tumor_percentage', 'brain_pixels', 'tumor_pixels', 'num_components', 'confidence', 'processing_time_s']

class HistoryManager:

    def __init__(self, history_path: Path) -> None:
        self.history_path = history_path
        self._ensure_file()

    def _ensure_file(self) -> None:
        self.history_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.history_path.exists():
            with open(self.history_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
                writer.writeheader()
            logger.info('History file created: %s', self.history_path)

    def add_entry(self, result: dict) -> None:
        row = {col: result.get(col, '') for col in HISTORY_COLUMNS}
        try:
            with open(self.history_path, 'a', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
                writer.writerow(row)
            logger.info('History entry added: %s', result.get('image_name'))
        except Exception as e:
            logger.error('Failed to write history entry: %s', e)

    def get_history(self) -> list[dict]:
        records: list[dict] = []
        try:
            with open(self.history_path, 'r', newline='', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                records = list(reader)
        except Exception as e:
            logger.error('Failed to read history: %s', e)
        return records

    def get_history_count(self) -> int:
        return len(self.get_history())

    def clear_history(self) -> None:
        try:
            with open(self.history_path, 'w', newline='', encoding='utf-8') as f:
                writer = csv.DictWriter(f, fieldnames=HISTORY_COLUMNS)
                writer.writeheader()
            logger.info('History cleared.')
        except Exception as e:
            logger.error('Failed to clear history: %s', e)

    def export_history(self, export_path: Optional[Path]=None) -> Path:
        import shutil
        from src.utils import timestamp_str
        if export_path is None:
            export_path = self.history_path.parent / f'history_export_{timestamp_str()}.csv'
        shutil.copy2(str(self.history_path), str(export_path))
        logger.info('History exported to: %s', export_path)
        return export_path

    def get_summary_stats(self) -> dict:
        records = self.get_history()
        if not records:
            return {'total_analyses': 0, 'tumor_detected_count': 0, 'avg_tumor_pct': 0.0, 'severity_counts': {}}
        total = len(records)
        detected = sum((1 for r in records if r.get('tumor_detected', '').lower() == 'true'))
        pcts = []
        for r in records:
            try:
                pcts.append(float(r.get('tumor_percentage', 0)))
            except ValueError:
                pass
        avg_pct = sum(pcts) / len(pcts) if pcts else 0.0
        severity_counts: dict[str, int] = {}
        for r in records:
            sev = r.get('severity', 'Unknown')
            severity_counts[sev] = severity_counts.get(sev, 0) + 1
        return {'total_analyses': total, 'tumor_detected_count': detected, 'avg_tumor_pct': round(avg_pct, 2), 'severity_counts': severity_counts}