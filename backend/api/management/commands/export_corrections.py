"""Management command: export corrections to CSV.

Usage:
    python manage.py export_corrections
    python manage.py export_corrections --output /tmp/corrections.csv
    python manage.py export_corrections --stem bass
"""

import csv
import os

from django.conf import settings
from django.core.management.base import BaseCommand

from api.models import Correction


class Command(BaseCommand):
    help = "Export all corrections to a CSV file."

    def add_arguments(self, parser):
        parser.add_argument(
            "--output",
            default="corrections.csv",
            help="Output CSV file path (default: corrections.csv)",
        )
        parser.add_argument(
            "--stem",
            default=None,
            help="Optional stem filter (vocals, bass, drums, other)",
        )

    def handle(self, *args, **options):
        output_path = options["output"]
        stem_filter = options["stem"]

        qs = Correction.objects.all().order_by("created_at")
        if stem_filter:
            qs = qs.filter(stem=stem_filter)

        count = 0
        with open(output_path, "w", newline="", encoding="utf-8") as csvfile:
            writer = csv.writer(csvfile)
            writer.writerow([
                "job_id",
                "stem",
                "edit_type",
                "orig_start",
                "orig_end",
                "orig_pitch",
                "corr_start",
                "corr_end",
                "corr_pitch",
                "audio_path",
            ])

            for correction in qs.iterator():
                orig = correction.original_note or {}
                corr = correction.corrected_note or {}

                audio_path = os.path.join(
                    settings.MEDIA_ROOT,
                    "jobs",
                    correction.job_id,
                    f"{correction.stem}.wav",
                )

                writer.writerow([
                    correction.job_id,
                    correction.stem,
                    correction.edit_type,
                    orig.get("start", ""),
                    orig.get("end", ""),
                    orig.get("pitch", ""),
                    corr.get("start", ""),
                    corr.get("end", ""),
                    corr.get("pitch", ""),
                    audio_path,
                ])
                count += 1

        self.stdout.write(
            self.style.SUCCESS(
                f"Exported {count} correction(s) to {output_path}"
            )
        )
