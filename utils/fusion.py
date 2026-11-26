"""Align and fuse character predictions from the two Rosetta-HTR branches."""


def fuse_predictions(contextual, standard, out_of_context="*"):
    """Use confidence after edit-distance alignment, with OCR fallback at OOC."""
    n, m = len(contextual), len(standard)
    matrix = [list(range(m + 1))]
    for i, (context_char, _) in enumerate(contextual, start=1):
        row = [i]
        for j, (standard_char, _) in enumerate(standard, start=1):
            mismatch = context_char != standard_char
            row.append(min(matrix[i - 1][j - 1] + mismatch, matrix[i - 1][j] + 1, row[-1] + 1))
        matrix.append(row)

    result = []
    i, j = n, m
    while i or j:
        if i and j:
            context_char, context_score = contextual[i - 1]
            standard_char, standard_score = standard[j - 1]
            mismatch = context_char != standard_char
            if matrix[i][j] == matrix[i - 1][j - 1] + mismatch:
                use_ocr = context_char == out_of_context or standard_score >= context_score
                result.append(standard_char if use_ocr else context_char)
                i, j = i - 1, j - 1
                continue
        if i and matrix[i][j] == matrix[i - 1][j] + 1:
            char, _ = contextual[i - 1]
            if char != out_of_context:
                result.append(char)
            i -= 1
        else:
            result.append(standard[j - 1][0])
            j -= 1
    return "".join(reversed(result))
