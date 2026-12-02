# From Attachment to Alienation

Detecting Dependency-Inducing Language Across AI Companion Conversations

Shivam Shukla and Dhruv Ram | LJ University, Gujarat, India

## Overview
This project proposes an attachment-grounded computational audit framework for dependency-inducing language in AI companion conversations. It measures companion language rather than diagnosing users.

## Taxonomy
Six categories: exclusivity and social substitution, dependency normalization, autonomy undermining, guilt induction, love-bombing, and exit friction.

## Preliminary evaluation (synthetic data only)
160 synthetic conversations, 1,280 AI utterances, seven classes including healthy/none. Unseen-phrasing macro-F1: keyword rules 0.89, TF-IDF + logistic regression 0.50, and exit-context-aware logistic regression 0.62. Exit friction versus guilt accuracy improved from 0.41 to 0.92 on shared synthetic phrasings.

## Limitations and future work
Generator-assigned labels and template-generated data do not establish real-world validity. Independent human annotation, reliability testing, benchmark evaluation, stronger classifiers and trajectory analysis remain future work. The intended application is aggregate auditing, not individual user monitoring.
