from pydantic import BaseModel
from typing import Literal, List

class RelevanceClassification(BaseModel):
    """Decide whether query is relevant to chatbot or not"""
    relevant: bool

class InputClassification(BaseModel):
    """Decide what category the inquiry falls into."""
    category: Literal[
        "Emergency support contact information",
        "Event information",
        "Shelter information",
        "Requesting shelter placement",
        "None of these categories"
    ] 
    language: Literal[
        'English', 
        'Spanish',
        'French_Haitian_or_Cajun',
        'German_or_other_West_Germanic_languages',
        'Russian_Polish_or_other_Slavic_languages',
        'Other_Indo_European_languages', 
        'Korean',
        'Chinese', 
        'Vietnamese', 
        'Tagalog',
        'Other_Asian_and_Pacific_Island_languages', 
        'Arabic',
        'Other'
    ]

class Age(BaseModel):
    age: Literal[
        "Age_Under_5",
        "Age_5_to_17", 
        "Age_18_to_29", 
        "Age_30_to_39", 
        "Age_40_to_49",
        "Age_50_to_64", 
        "Age_65_and_over",
        'No age info'
    ]

class Disability(BaseModel):
    disability: Literal[
       'Disability_Hearing',
       'Disability_Vision', 
       'Disability_Cognitive', 
       'Disability_Ambulatory',
       'Disability_Self_Care', 
       'Disability_Independent_Living',
       'No_disability'
    ]

class MedicalNeed(BaseModel):
    medical_need: Literal[
        "medical_need",
        "no_medical_need"
    ]

class Transportation(BaseModel):
    transportation: Literal[
        "Transportation_No_vehicle_available",
        "Transportation_Vehicle_available"
    ]

class Pet(BaseModel):
    pet: Literal[
        "no_pet",
        "has_pet"
    ]

class HouseholdInfo(BaseModel):
    num_people_in_household: Literal[
        'Household_Two_people',
        'Household_Three_people', 
        'Household_Four_people',
        'Household_Five_people', 
        'Household_Six_people',
        'Household_Seven_or_more_people'
    ] | None = None  # Default to None
    age: List[Age] | None = None  # Default to None
    disability: List[Disability] | None = None  # Default to None
    medical_need: List[MedicalNeed] | None = None  # Default to None
    transportation: List[Transportation] | None = None  # Default to None
    pets: List[Pet] | None = None  # Default to None


class FieldRetryDict(BaseModel):
    num_people_in_household: bool
    age: bool
    disability: bool
    medical_need: bool
    transportation: bool
    pets: bool

class ValidationResponse(BaseModel):
    fields_found: FieldRetryDict
    prompt: str