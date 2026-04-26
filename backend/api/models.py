from django.db import models


class Correction(models.Model):
    job_id = models.CharField(max_length=64, db_index=True)
    stem = models.CharField(max_length=16)
    edit_type = models.CharField(
        max_length=8,
        choices=[("add", "Add"), ("modify", "Modify"), ("delete", "Delete")],
    )
    original_note = models.JSONField(null=True, blank=True)
    corrected_note = models.JSONField(null=True, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        indexes = [
            models.Index(fields=["job_id", "stem"]),
        ]

    def __str__(self):
        return f"{self.job_id}/{self.stem} - {self.edit_type}"
