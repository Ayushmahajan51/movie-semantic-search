from rest_framework import serializers


class MovieMatchSerializer(serializers.Serializer):
    """Shape of each result: {"title", "description", "similarity"}."""

    title = serializers.CharField()
    description = serializers.CharField()
    similarity = serializers.FloatField()
