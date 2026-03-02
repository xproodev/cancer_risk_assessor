"""Patient data retrieval tool."""
import json
from typing import Optional
from pathlib import Path

from app.config import settings


class PatientDataRetriever:
    """Retrieves patient data from the simulated database."""

    def __init__(self):
        """Initialize the patient data retriever."""
        self.patients_file = settings.patients_file
        self._patients_cache = None

    def _load_patients(self) -> dict:
        """Load patients from JSON file into cache."""
        if self._patients_cache is None:
            try:
                with open(self.patients_file, 'r', encoding='utf-8') as f:
                    patients = json.load(f)
                    self._patients_cache = {
                        p["patient_id"]: p for p in patients
                    }
            except FileNotFoundError:
                raise FileNotFoundError(
                    f"Patients file not found at {self.patients_file}. "
                    "Please ensure patients.json exists in the data directory."
                )
            except json.JSONDecodeError as e:
                raise ValueError(f"Invalid JSON in patients file: {e}")
        return self._patients_cache

    def get_patient(self, patient_id: str) -> Optional[dict]:
        """
        Retrieve a patient by ID.

        Args:
            patient_id: The unique patient identifier

        Returns:
            Patient data dict or None if not found
        """
        patients = self._load_patients()
        return patients.get(patient_id)

    def get_all_patients(self) -> list[dict]:
        """Get all patients."""
        patients = self._load_patients()
        return list(patients.values())

    def patient_exists(self, patient_id: str) -> bool:
        """Check if a patient exists."""
        patients = self._load_patients()
        return patient_id in patients


# Global instance
patient_retriever = PatientDataRetriever()


def get_patient_data(patient_id: str) -> dict:
    """
    Tool function to retrieve patient data by ID.

    This is the function that will be called by the agent.

    Args:
        patient_id: The unique patient identifier (e.g., "PT-101")

    Returns:
        Patient data dictionary including demographics and symptoms

    Raises:
        ValueError: If patient not found
    """
    patient = patient_retriever.get_patient(patient_id)
    if not patient:
        raise ValueError(
            f"Patient with ID '{patient_id}' not found. "
            f"Available IDs: {list(patient_retriever._load_patients().keys())}"
        )
    return patient
