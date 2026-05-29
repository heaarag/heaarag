from abc import ABC, abstractmethod
from typing import List, Dict



class Attributor(ABC):
    @abstractmethod
    def get_sentence_scores(self, query: str, answer: str, documents: List[str]) -> Dict[str, float]:
        """
        Must break `documents` down into sentences/passages, score them against the answer, 
        and return a dictionary mapping {Sentence_String: Score_Float}.
        """
        pass
