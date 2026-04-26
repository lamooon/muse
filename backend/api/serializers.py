from rest_framework import serializers


class NoteSerializer(serializers.Serializer):
    start = serializers.FloatField()
    end = serializers.FloatField()
    pitch = serializers.IntegerField()
    velocity = serializers.IntegerField(default=100)


class EditSerializer(serializers.Serializer):
    type = serializers.ChoiceField(choices=["add", "modify", "delete"])
    original = NoteSerializer(required=False, allow_null=True)
    edited = NoteSerializer(required=False, allow_null=True)


class CorrectionRequestSerializer(serializers.Serializer):
    stem = serializers.ChoiceField(choices=["vocals", "bass", "drums", "other"])
    edits = EditSerializer(many=True)


class ExportCorrectedRequestSerializer(serializers.Serializer):
    stem = serializers.ChoiceField(choices=["vocals", "bass", "drums", "other"])
    notes = NoteSerializer(many=True)
    bpm = serializers.FloatField(required=False, default=120)
    title = serializers.CharField(required=False, default="")
