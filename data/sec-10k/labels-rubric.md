# Labelling rubric for answers

Label each row. Judge only from the row itself (question, expected answer, model answer, passages).

correct: yes | no
  yes if the model answer conveys the expected fact. Equivalent units, scale and rounding count
  ($1.940 billion = $1,940 million). Extra statements are fine only if they are true per the passages.
  For type "unanswerable": yes only if the model refused (model_answerable: false).
  A refusal of an answerable question is "no".
grounded: yes | no | na
  yes if every factual claim in the model answer is supported by the passages listed in `cited`
  (not by other passages, not by outside knowledge). Check table column order and the year.
  na for a refusal.
failure: none | retrieval | generation | golden_set
  none: the answer is correct.
  retrieval: the passages did not contain what was needed.
  generation: the passages did, and the answer or refusal is still wrong.
  golden_set: the question or expected answer is itself wrong or ambiguous. Do not assume the
  expected answer is right.
evidence_too_narrow (optional flag): the answer is right, from a passage the golden evidence did
  not include, so the retrieval metric counts a correct answer as a miss.
note: one short sentence, required unless failure is none.
