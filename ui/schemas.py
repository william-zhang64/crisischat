from pydantic import BaseModel
from typing import Literal, List, Optional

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
    age: Optional[Literal[
        "Age_Under_5",
        "Age_5_to_17", 
        "Age_18_to_29", 
        "Age_30_to_39", 
        "Age_40_to_49",
        "Age_50_to_64", 
        "Age_65_and_over",
        'No age info'
    ]]= None

class Disability(BaseModel):
    disability: Optional[Literal[
       'Disability_Hearing',
       'Disability_Vision', 
       'Disability_Cognitive', 
       'Disability_Ambulatory',
       'Disability_Self_Care', 
       'Disability_Independent_Living',
       'No_disability'
    ]] = None

class MedicalNeed(BaseModel):
    medical_need: Optional[Literal[
        "medical_need",
        "no_medical_need"
    ]] = None

class Transportation(BaseModel):
    transportation: Optional[Literal[
        "Transportation_No_vehicle_available",
        "Transportation_Vehicle_available"
    ]] = None

class Pet(BaseModel):
    pet: Optional[Literal[
        "no_pet",
        "has_pet"
    ]] = None

class HouseholdInfo(BaseModel):
    num_people_in_household: Optional[Literal[
        'Household_One_person',
        'Household_Two_people',
        'Household_Three_people', 
        'Household_Four_people',
        'Household_Five_people', 
        'Household_Six_people',
        'Household_Seven_or_more_people',
    ]] = None  
    age: List[Age]
    disability: List[Disability]
    medical_need: List[MedicalNeed]
    transportation: List[Transportation]
    pets: List[Pet]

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