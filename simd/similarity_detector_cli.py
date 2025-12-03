#!/usr/bin/env python3
"""
similarity_detector_cli.py
Author: Ameya Deshpande
Updated: 03 December 2025

DEFAULT USAGE:
python3 similarity_detector_cli.py <dir>

This will run the similarity detector on all subfiles/subfolders of the given directory.
It first processes each subfile/subdirectory of the given directory into fingerprints.
It will then check each fingerprint against all other fingerprints to get similarity scores.
The highest-similarity matches will be written as an output report to a .csv file.

EXAMPLE USAGE:
python3 similarity_detector_cli.py path/to/dir -n100 -d2 -x -m "*.c" "*.h" -b boilerplate.c ../tmp/boilerplate2.c -o report.csv
"""


#####################################################################################################
#                                              IMPORT                                               #
#####################################################################################################


# Python libraries
import os
import sys

# Main libraries
import argparse
import numpy as np
import pandas as pd

# Peripheral struct libraries
import abc
import attr
import datetime
import fnmatch
import hashlib
import json
import pathlib
import pickle
import pygments
import pygments.lexers
import pygments.util
import re
import tempfile
import tarfile
import time

_match_factor = 1
_compress_factor = 10

#####################################################################################################
#                                              STRUCTS                                              #
#####################################################################################################


# Determine the best Pygments lexer to be used for the specified file
def get_lexer(filename, text):
    try:
        return pygments.lexers.get_lexer_for_filename(filename)
    except pygments.util.ClassNotFound:
        try:
            return pygments.lexers.guess_lexer(text)
        except pygments.util.ClassNotFound:
            return pygments.lexers.special.TextLexer()

# Get processed token list for a file using a Pygments lexer
def get_token_generator(lexer, text):
    unprocessed_tokens = lexer.get_tokens_unprocessed(text)
    tokens = []
    
    prevToken = None
    for token in unprocessed_tokens:
        if prevToken:
            tokens.append(Token(start=prevToken[0], end=token[0],
                                type=prevToken[1], val=prevToken[2]))

        prevToken = token

    if prevToken:
        tokens.append(Token(start=prevToken[0], end=len(text),
                            type=prevToken[1], val=prevToken[2]))
    return tokens

# Lexers and processing create lists of Tokens
@attr.define(slots=True, hash=True)
class Token:
    """
    start: the inclusive start character index of the token
    end: the exclusive end character index of the token
    type: the Pygments token type
    val: the string contents of the token
    """
    start = attr.field(eq=False)
    end = attr.field(eq=False)
    type = attr.field()
    val = attr.field()

# After reducion, a list of Tokens are processed into a list of Reduced Tokens
@attr.define(slots=True, hash=True)
class ReducedToken:
    """
    start: the inclusive start character index of the token
    end: the exclusive end character index of the token
    val: the string contents of the token
    """
    start = attr.field(eq=False)
    end = attr.field(eq=False)
    val = attr.field()

class IterationRegistry(abc.ABCMeta):
    REGISTRY = {}

    def __new__(mcls, name, bases, attrs):
        cls = abc.ABCMeta.__new__(mcls, name, bases, attrs)
        if attrs.get("_{}__register".format(name), True):
            mcls.REGISTRY[name] = cls
        return cls
    
    @classmethod
    def get(cls, name):
        return cls.REGISTRY[name]

    @classmethod
    def get_registry(cls):
        return dict(cls.REGISTRY)


class Iteration(metaclass=IterationRegistry):
    __register = False
    default = False
    alias = ''
    shortalias = ''

    @abc.abstractmethod
    def preprocessors(self):
        pass

    @abc.abstractmethod
    def reducers(self):
        pass

    @abc.abstractmethod
    def comparator(self):
        pass

class FilePair:
    def __init__(self, file1, file2):
        self.file1 = file1
        self.file2 = file2
        self.similarity_max = 0
        self.mode_max = None
    
    def set_similarity_max(self, similarity_max):
        self.similarity_max = similarity_max
    
    def set_mode_max(self, mode_max):
        self.mode_max = mode_max
    
    def as_tuple(self):
        return (self.file1, self.file2, self.similarity_max, self.mode_max)


#####################################################################################################
#                                           PREPROCESSORS                                           #
#####################################################################################################


# Remove all whitespace tokens
def remove_whitespace(tokens):
    for tok in tokens:
        val = tok.val
        if tok.type in pygments.token.Text:
            val = "".join(tok.val.split())
        if val:
            tok.val = val
            yield tok

# Normalize the names of built-in Keyword Type tokens to `t`
def normalise_types(tokens):
    for tok in tokens:
        if tok.type in pygments.token.Keyword.Type:
            tok.val = "t"
        yield tok

# Remove all comments from tokens
def remove_comments(tokens):
    for tok in tokens:
        if tok.type not in (pygments.token.Comment.Multiline, pygments.token.Comment.Single, pygments.token.Comment.Hashbang):
            yield tok

# Normalise all text from tokens to lower case
def normalise_case(tokens):
    for tok in tokens:
        tok.val = tok.val.lower()
        yield tok

# Normalise the names of all identifiers/variables to `v`
def normalise_identifiers(tokens):
    for tok in tokens:
        if tok.type in pygments.token.Name:
            tok.val = "v"
        yield tok

# Normalise the names of all string literal tokens to `""`
def normalise_string_literals(tokens):
    string_token = None
    for tok in tokens:
        if tok.type in pygments.token.String:
            if string_token is None:
                string_token = attr.evolve(tok, val='""')
            elif tok.type == string_token.type:
                string_token.end = tok.end
            else:
                yield string_token
                string_token = attr.evolve(tok, val='""')
        else:
            if string_token is not None:
                yield string_token
                string_token = None
            yield tok
    if string_token is not None:
        yield string_token

# Normalise numeric literal tokens to their types
def normalise_numeric_literals(tokens):
    for tok in tokens:
        if tok.type in pygments.token.Number.Integer:
            tok.val = "INT"
            yield tok
        elif tok.type in pygments.token.Number.Float:
            tok.val = "FLOAT"
            yield tok
        elif tok.type in pygments.token.Number:
            tok.val = "NUM"
            yield tok
        else:
            yield tok

# Leave exclusively identifier/variable tokens
def only_identifiers(tokens):
    for tok in tokens:
        if tok.type in pygments.token.Name:
            yield tok

# Leave exclusively comment tokens
def only_comments(tokens):
    for t in tokens:
        if t.type == pygments.token.Comment.Single or t.type == pygments.token.Comment.Multiline:
            yield t

# Split token list into tokens containing one word each
def split_on_words(tokens):
    for tok in tokens:
        alpha_only_text = re.sub("[^a-zA-Z'_-]", " ", tok.val)
        for val, (start, end) in ((m.group(0), (m.start(), m.end())) for m in re.finditer(r'\S+', alpha_only_text)):
            yield Token(tok.start + start, tok.start + end, tok.type, val)

# Split token list into tokens containing one character each
def split_on_characters(tokens):
    for tok in tokens:
        for i, c in enumerate(tok.val):
            yield Token(start=tok.start + i,
                        end=tok.start + i + 1,
                        type=pygments.token.Text,
                        val=c)

# Split token list into tokens on whitespace
def split_on_whitespace(tokens):
    for tok in tokens:
        for val, (start, end) in ((m.group(0), (m.start(), m.end())) for m in re.finditer(r'\S+', tok.val)):
            yield Token(tok.start + start, tok.start + end, tok.type, val)

# Debugging: print each token in the token list
def token_printer(tokens):
    for tok in tokens:
        print(tok)
        yield tok

# Debugging: print the value from each token in the token list
def text_printer(tokens):
    for tok in tokens:
        print(tok.val, end="")
        yield tok


#####################################################################################################
#                                            COMPARATORS                                            #
#####################################################################################################


class Comparator(metaclass=abc.ABCMeta):
    """
    Abstract base class for comparators which specify how submissions
    should be scored and compared.
    """

    @abc.abstractmethod
    def compare(self, text1, text2, boilerplate=set(), debug = False):
        pass

# RKRGST (Running Karp-Rabin Greedy String Tiling) algorithm for finding substring matches
# Returns overlap coefficient score and Jaccard index similarity score
class greedy_string_tiling(Comparator):

    __slots__ = ["threshold"]

    def __init__(self, threshold=20):
        self.threshold = threshold

    def compare(self, text1, text2, boilerplate=set(), debug = False):

        # Subroutine, compares equality of unmatched tokens in range of texts
        def compare_tokens(n1, n2, tokens1, tokens2):
            try:
                if not tokens1[n1][1] and not tokens2[n2][1]: # Return unequal when tokens are already marked
                    return tokens1[n1][0] == tokens2[n2][0] # Check equality
            except IndexError:
                return False  # Return unequal when out of range
            return False

        tiles = []
        swapped = False
        num_tokens1 = len(text1)
        num_tokens2 = len(text2)
        tokens1_arr = list([x, False] for x in text1)
        tokens2_arr = list([x, False] for x in text2)

        # Optimise by iterating on the shorter text
        if num_tokens2 < num_tokens1:
            num_tokens1, num_tokens2 = num_tokens2, num_tokens1
            tokens1_arr, tokens2_arr = tokens2_arr, tokens1_arr
            swapped = True
        
        # Search for largest match of substrings in texts
        match_searching = True
        while match_searching:
            max_match = self.threshold
            matches = []
            for n1, [_, match1] in enumerate(tokens1_arr):
                if match1:
                    continue

                for n2, [_, match2] in enumerate(tokens2_arr):
                    if match2:
                        continue
                    
                    # Check for longest substring starting from pos: n1 in text1, and pos: n2 in text2
                    result_len = 0
                    while compare_tokens(n1 + result_len, n2 + result_len, tokens1_arr, tokens2_arr):
                        result_len += 1
                    
                    if result_len == max_match:
                        # Check match doesn't overlap with any existing matches
                        valid_match = True
                        for (pos1, pos2, match_len) in matches:
                            if (n1 >= pos1 and n1 <= pos1 + match_len - 1) or (n2 >= pos2 and n2 <= pos2 + match_len - 1):
                                valid_match = False
                        
                        if valid_match:
                            matches.append((n1, n2, result_len))
                    elif result_len > max_match:
                        max_match = result_len
                        matches = [(n1, n2, result_len)]

            # Add all longest matches to found substring matches
            for (pos1, pos2, match_len) in matches:
                display = ''
                for token_pos in range(0,match_len):
                    tokens1_arr[pos1 + token_pos][1] = True # Marked as processed already
                    tokens2_arr[pos2 + token_pos][1] = True # Marked as processed already 
                    display += str(tokens1_arr[pos1 + token_pos][0])
                tile = {
                    'text1_pos': pos1,
                    'text2_pos': pos2,
                    'length': match_len,
                    'display': display
                }
                tiles.append(tile)

            if max_match <= self.threshold:
                match_searching = False

        # Reverse back to original order
        if swapped:
            for tile in tiles:
                tile['text1_pos'], tile['text2_pos'] = tile['text2_pos'], tile['text1_pos']
        
        # Output each matched substring, in descending length order
        if debug:
            print(json.dumps(tiles, indent = 2))
            print()
        
        # Return the final GST score
        output_match_len = sum([x['length'] for x in tiles])
        output_overlap_len = min(num_tokens1, num_tokens2)
        output_jaccard_len = num_tokens1 + num_tokens2 - output_match_len
        scores = {
            'total_match_len': output_match_len,
            'total_overlap_union_len': output_overlap_len,
            'total_overlap_score': output_match_len / output_overlap_len,
            'total_jaccard_union_len': output_jaccard_len,
            'total_jaccard_score': output_match_len / output_jaccard_len
        }
        return scores

# Match character to character in two texts
class token_match_algorithm(Comparator):
    
    __slots__ = ["window_size"]

    def __init__(self, window_size=1):
        self.window_size = window_size

    def compare(self, text1, text2, boilerplate=set(), debug = False):
        # Subroutine, adds character to dictionary for frequency map of a string
        def add_to_dict(char_map, next):
            char_map[next] = char_map.get(next, 0) + 1
            return char_map
        
        num_matched = 0
        num_unmatched = 0
        num_tokens1 = len(text1)
        num_tokens2 = len(text2)
        num_counted_tokens1 = 0
        num_counted_tokens2 = 0

        dict_text1 = {}
        for i in range(0, num_tokens1 - self.window_size + 1):
            check = tuple(tok.val for tok in text1[i : i + self.window_size])
            if check in boilerplate:
                continue
            num_counted_tokens1 += 1
            dict_text1 = add_to_dict(dict_text1, check)
        dict_text2 = {}
        for i in range(0, num_tokens2 - self.window_size + 1):
            check = tuple(tok.val for tok in text2[i : i + self.window_size])
            if check in boilerplate:
                continue
            num_counted_tokens2 += 1
            dict_text2 = add_to_dict(dict_text2, check)
        
        # dict_text1 = functools.reduce(add_to_dict, text1, {})
        # dict_text2 = functools.reduce(add_to_dict, text2, {})
        
        for key1, val1 in dict_text1.items():
            if key1 in dict_text2:
                val2 = dict_text2[key1]
                num_matched += min(val1, val2)
                num_unmatched += abs(val1 - val2)
            else:
                num_unmatched += val1
        
        for key2, val2 in dict_text2.items():
            if key2 not in dict_text1:
                num_unmatched += val2
        
        if debug:
            output_dict_text1 = dict(sorted(dict_text1.items(), key=lambda item: item[1], reverse=True))
            output_dict_text2 = dict(sorted(dict_text2.items(), key=lambda item: item[1], reverse=True))

            print(json.dumps(output_dict_text1, indent = 2))
            print()
            print(json.dumps(output_dict_text2, indent = 2))
            print()

        output_match_len = num_matched
        output_overlap_len = max(1, min(num_counted_tokens1, num_counted_tokens2))
        output_jaccard_len = max(1, num_matched + num_unmatched)
        scores = {
            'total_match_len': output_match_len,
            'total_overlap_union_len': output_overlap_len,
            'total_overlap_score': output_match_len / output_overlap_len,
            'total_jaccard_union_len': output_jaccard_len,
            'total_jaccard_score': output_match_len / output_jaccard_len
        }
        return scores


#####################################################################################################
#                                             REDUCERS                                              #
#####################################################################################################


class Reducer(metaclass=abc.ABCMeta):
    """
    Abstract base class for reducers which reduce file size.
    """

    @abc.abstractmethod
    def reduce(self, text):
        pass

class token_to_tuple(Reducer):

    __slots__ = ["append_type"]

    def __init__(self, append_type=True):
        self.append_type = append_type

    def reduce(self, tokens):
        for token in tokens:
            if self.append_type:
                yield ReducedToken(start=token.start, end=token.end, val=(token.type, token.val))
            else:
                yield ReducedToken(start=token.start, end=token.end, val=token.val)

def deterministic_hash(token_val):
    if isinstance(token_val, tuple):
        token_val = pickle.dumps(token_val)
    
    hash_object = hashlib.sha1()
    hash_object.update(token_val)
    return hash_object.hexdigest()

class create_windows(Reducer):

    __slots__ = ["window_size"]

    def __init__(self, window_size=1, delim=""):
        self.window_size = window_size
        self.delim = delim

    def reduce(self, tokens):
        if self.window_size <= 1:
            for token in tokens:
                yield ReducedToken(start=token.start, end=token.end, val=token.val)
        else:
            tokens = list(tokens)
            for i in range(0, len(tokens) - self.window_size + 1):
                reduced_start = min(tok.start for tok in tokens[i : i + self.window_size])
                reduced_end = max(tok.end for tok in tokens[i : i + self.window_size])
                yield ReducedToken(start=reduced_start, end=reduced_end, val=tuple(tok.val for tok in tokens[i : i + self.window_size]))

class apply_hash(Reducer):

    __slots__ = ["hash_function", "window_size"]

    def __init__(self, hash_function, window_size=1):
        self.hash_function = hash_function
        self.window_size = window_size

    def reduce(self, tokens):
        if self.window_size <= 1:
            for token in tokens:
                yield ReducedToken(start=token.start, end=token.end, val=self.hash_function(token.val))
        else:
            tokens = list(tokens)
            for i in range(0, len(tokens) - self.window_size + 1):
                reduced_start = min(tok.start for tok in tokens[i : i + self.window_size])
                reduced_end = max(tok.end for tok in tokens[i : i + self.window_size])
                yield ReducedToken(start=reduced_start, end=reduced_end, val=self.hash_function(tuple(tok.val for tok in tokens[i : i + self.window_size])))

class winnowing(Reducer):

    __slots__ = ["hash_function", "window_size"]

    def __init__(self, window_size=1):
        self.window_size = window_size

    def reduce(self, tokens):
        if self.window_size <= 1:
            for token in tokens:
                yield token
        else:
            tokens = list(tokens)
            last_min_token = None
            for i in range(0, len(tokens) - self.window_size + 1):
                min_token = min(tokens[i : i + self.window_size], key=lambda item: item.val)
                if last_min_token != min_token:
                    last_min_token = min_token
                    yield min_token


#####################################################################################################
#                                            ITERATIONS                                             #
#####################################################################################################


# class character_gst(Iteration):
#     """Leaves every character unchanged, then uses GST to get the similarity score."""
#     default = True
#     alias = 'Characters - Greedy String Tiling'
#     shortalias = 'characterGST'
#     preprocessors = [preprocessors.split_on_characters]
#     reducers = []
#     comparator = comparators.greedy_string_tiling(threshold=30)

class character_full_token(Iteration):
    """Leaves every character unchanged, then checks all substrings to get the similarity score."""
    default = True
    alias = 'Characters'
    shortalias = 'characters'
    preprocessors = [split_on_characters]
    reducers = [token_to_tuple(append_type=True),
                apply_hash(hash_function=hash, window_size=30),
                winnowing(window_size=_compress_factor)]
    comparator = token_match_algorithm(window_size=_match_factor)

# class exact_full_token(Iteration):
#     """Leaves every token unchanged, then checks all substrings to get the similarity score."""
#     default = True
#     alias = 'Tokens'
#     shortalias = 'tokens'
#     preprocessors = []
#     reducers = [reducers.token_to_tuple(append_type=True),
#                 reducers.apply_hash(hash_function=hash, window_size=20)]
#     comparator = comparators.token_match_algorithm(window_size=1)

class structure_full_token(Iteration):
    """Removal of whitespace, comments, and structure normalisation, then checks all substrings to get the similarity score."""
    default = True
    alias = 'Normalised Code'
    shortalias = 'codeNormalised'
    preprocessors = [remove_whitespace,
                     remove_comments,
                     normalise_identifiers,
                     normalise_types,
                     normalise_string_literals,
                     normalise_numeric_literals]
    reducers = [token_to_tuple(append_type=True),
                apply_hash(hash_function=hash, window_size=20),
                winnowing(window_size=_compress_factor)]
    comparator = token_match_algorithm(window_size=_match_factor)

# class nospaces_full_token(Iteration):
#     """Removes whitespace only, then checks all substrings to get the similarity score."""
#     default = True
#     alias = 'No Whitespace'
#     shortalias = 'nowhitespace'
#     preprocessors = [preprocessors.split_on_whitespace,
#                      preprocessors.remove_whitespace]
#     reducers = [reducers.token_to_tuple(append_type=True),
#                 reducers.apply_hash(hash_function=hash, window_size=20)]
#     comparator = comparators.token_match_algorithm(window_size=1)

# class nocomments_full_token(Iteration):
#     """Removes comments only, then checks all substrings to get the similarity score."""
#     alias = 'No Comments'
#     shortalias = 'nocomments'
#     preprocessors = [preprocessors.remove_comments]
#     reducers = [reducers.token_to_tuple(append_type=True),
#                 reducers.apply_hash(hash_function=hash, window_size=20)]
#     comparator = comparators.token_match_algorithm(window_size=1)

# class code_full_token(Iteration):
#     """Removes comments and whitespace, then checks all substrings to get the similarity score."""
#     alias = 'Code'
#     shortalias = 'code'
#     preprocessors = [preprocessors.remove_comments,
#                      preprocessors.split_on_whitespace,
#                      preprocessors.remove_whitespace]
#     reducers = [reducers.token_to_tuple(append_type=True),
#                 reducers.apply_hash(hash_function=hash, window_size=20)]
#     comparator = comparators.token_match_algorithm(window_size=1)

# TODO: change to English analysis
# class misspellings(Iteration):
#     """Keeps only comments, then GST to generate the similarity score."""
#     alias = 'Comments - English Syntax Analysis'
#     shortalias = 'commentsMispellings'
#     preprocessors = [preprocessors.only_comments,
#                      preprocessors.normalise_case,
#                      preprocessors.split_on_words]
#     reducers = [reducers.token_to_tuple(append_type=True),
#                 reducers.create_windows(window_size=5)]
#     comparator = comparators.greedy_string_tiling(threshold=10)


#####################################################################################################
#                                              HELPERS                                              #
#####################################################################################################


def file_valid_match(file, matches):
    for match in matches:
        if fnmatch.fnmatch(file, match):
            return True
    return False

# Extract one tar compressed submission, and add to the file list
def extract_tar(files, matches, tarpath, tarname):
    with tempfile.TemporaryDirectory() as similarity_detector_tmpdir:
        tarfullpath = os.path.join(tarpath, tarname)
        with tarfile.open(tarfullpath) as tar:
            tar.extractall(path=similarity_detector_tmpdir)
        text = []
        for current_path, _, filenames in os.walk(similarity_detector_tmpdir):
            for file in filenames:
                if not file_valid_match(file, matches):
                    continue

                full_file = os.path.join(current_path, file)
                try:
                    with open(full_file, 'r', encoding="utf8") as readfile:
                        textadd = readfile.read()
                        text.append((file, textadd))
                except FileNotFoundError:
                    sys.exit(f"Error: The file '{full_file}' was not found.")
                except Exception as e:
                    sys.exit(f"An error occurred: {e}")
        
        if not text:
            return files

        current_folder_name = os.path.basename(tarpath)
        files.append((current_folder_name, tuple(text), []))
        print(f"Registered {current_folder_name}...")
    
    return files

# Walk through a directory, extracting tar files and registering the uncompressed files
def register_walk_extract(matches, extract_file, dirname, dirdepth):
    files = []
    if extract_file != '':
        initial_depth = dirname.count(os.sep)
        
        for current_path, _, filenames in os.walk(dirname):
            current_depth = current_path.count(os.sep) - initial_depth

            if current_depth > dirdepth and dirdepth >= 0:
                continue
            elif current_depth == dirdepth:
                for file in filenames:
                    if file == extract_file:
                        files = extract_tar(files, matches, current_path, file)
                
            elif dirdepth < 0:
                for file in filenames:
                    if file == extract_file:
                        files = extract_tar(files, matches, current_path, file)
    return files

# Walk through only one layer of a directory, registering any files as separate submissions
def register_no_walk(matches, dirname):
    files = []
    for subdir in os.listdir(dirname):
        path_subdir = os.path.join(dirname, subdir)

        if os.path.isfile(path_subdir):
            text = []

            if not file_valid_match(path_subdir, matches):
                continue
            
            try:
                with open(path_subdir, 'r', encoding="utf8") as readfile:
                    textadd = readfile.read()
                    text.append((path_subdir, textadd))
            except FileNotFoundError:
                sys.exit(f"Error: The file '{path_subdir}' was not found.")
            except Exception as e:
                sys.exit(f"An error occurred: {e}")
            
            if not text:
                continue

            files.append((subdir, tuple(text), []))
            print(f"Registered {subdir}...")
    return files

# Walk through layers of a directory, registering the subfolders at the specified depth as separate submissions
def register_lim_walk(matches, dirname, dirdepth):
    files = []
    initial_depth = dirname.count(os.sep)
    
    for current_path, _, filenames in os.walk(dirname):
        current_depth = current_path.count(os.sep) - initial_depth

        if current_depth > dirdepth and dirdepth >= 0:
            continue
        elif current_depth == dirdepth:
            text = []

            for file in filenames:
                if not file_valid_match(file, matches):
                    continue

                filepath = os.path.join(current_path, file)
                try:
                    with open(filepath, 'r', encoding="utf8") as readfile:
                        textadd = readfile.read()
                        text.append((file, textadd))
                except FileNotFoundError:
                    sys.exit(f"Error: The file '{filepath}' was not found.")
                except Exception as e:
                    sys.exit(f"An error occurred: {e}")
            
            if not text:
                continue
            
            current_folder_name = os.path.basename(current_path)
            files.append((current_folder_name, tuple(text), []))
            print(f"Registered {current_folder_name}...")
    return files

# Walk through layers of a directory, registering the subfolders at any depth as separate submissions
def register_walk(matches, dirname):
    files = []
    for current_path, _, filenames in os.walk(dirname):
        text = []
        for file in filenames:
            if not file_valid_match(file, matches):
                continue

            filepath = os.path.join(current_path, file)
            try:
                with open(filepath, 'r', encoding="utf8") as readfile:
                    textadd = readfile.read()
                    text.append((file, textadd))

            except FileNotFoundError:
                sys.exit(f"Error: The file '{filepath}' was not found.")
            except Exception as e:
                sys.exit(f"An error occurred: {e}")
            
        if not text:
            continue
        
        current_folder_name = os.path.basename(current_path)
        files.append((current_folder_name, tuple(text), []))
        print(f"Registered {file}...")
    return files

# Convert text files list to a tokenised files list
def tokenise_files(files, registry):
    for file in files:
        for iteration in registry:
            token_list = []
            for text in file[1]:
                lexer = get_lexer(text[0], text[1])
                tokens = get_token_generator(lexer, text[1])

                for preprocessor in iteration.preprocessors:
                    tokens = preprocessor(tokens)
                for reducer in iteration.reducers:
                    tokens = reducer.reduce(tokens)
                token_list.extend(tokens)
            file[2].append(tuple(token_list))
        print(f"Processed {file[0]}")
    return files

# Handle boilerplate code
def register_walk_boilerplate(bp_list, registry):
    boilerplate_tokens = []
    for iteration in registry:
        boilerplate_tokens.append(set())
    
    boilerplate_text = []
    for bp_dirname in bp_list:
        if os.path.isfile(bp_dirname):
            try:
                with open(bp_dirname, 'r', encoding="utf8") as readfile:
                    textadd = readfile.read()
                    boilerplate_text.append((bp_dirname, textadd))
            except FileNotFoundError:
                sys.exit(f"Error: boilerplate file '{bp_dirname}' was not found.")
            except Exception as e:
                sys.exit(f"An error occurred: {e}")
                
            print(f"Registered boilerplate file {bp_dirname}...")
        elif os.path.isdir(bp_dirname):
            for current_path, _, filenames in os.walk(bp_dirname):
                for file in filenames:
                    full_file = os.path.join(current_path, file)
                    try:
                        with open(full_file, 'r', encoding="utf8") as readfile:
                            textadd = readfile.read()
                            boilerplate_text.append((file, textadd))
                    except FileNotFoundError:
                        sys.exit(f"Error: The file '{full_file}' was not found.")
                    except Exception as e:
                        sys.exit(f"An error occurred: {e}")
            
                    print(f"Registered boilerplate file {file}...")
        
    if not boilerplate_text:
        return boilerplate_tokens

    for (itindex, iteration) in enumerate(registry):
        token_list = []
        for text in boilerplate_text:
            lexer = get_lexer(text[0], text[1])
            tokens = get_token_generator(lexer, text[1])

            for preprocessor in iteration.preprocessors:
                tokens = preprocessor(tokens)
            for reducer in iteration.reducers:
                tokens = reducer.reduce(tokens)
            token_list.extend(tokens)

            num_tokens = len(token_list)
            for i in range(0, num_tokens - _match_factor + 1):
                boilerplate_tokens[itindex].add(tuple(tok.val for tok in token_list[i:i+_match_factor]))
    
    print(f"Processed all boilerplate files\n")
    return boilerplate_tokens

# Compare files to get similarity scores
def compare_files(files, boilerplate_tokens, max_filepairs, registry):
    file_pairs = []

    # Get similarity score for each file pair
    for (file1_count, file1) in enumerate(files):
        for (file2_count, file2) in enumerate(files):
            if file1_count >= file2_count:
                continue
            
            max_jaccard = 0
            max_iteration_jaccard = ''
            next_file_pair = FilePair(file1[0], file2[0])

            for (itindex, iteration) in enumerate(registry):
                scores = iteration.comparator.compare(text1=file1[2][itindex], text2=file2[2][itindex], boilerplate=boilerplate_tokens[itindex])
                if (scores['total_match_len'] / scores['total_jaccard_union_len']) > max_jaccard:
                    max_jaccard = scores['total_match_len'] / scores['total_jaccard_union_len']
                    max_iteration_jaccard = iteration.alias
            
            next_file_pair.set_similarity_max(max_jaccard)
            next_file_pair.set_mode_max(max_iteration_jaccard)

            file_pairs.append(next_file_pair.as_tuple())
            score_fmt = "{:.2f}%".format(max_jaccard * 100)
            print(f"Checked {file1[0]} against {file2[0]} with a score of {score_fmt}...")

    file_pairs.sort(key=lambda x: x[2], reverse=True)

    if len(file_pairs) > max_filepairs:
        del file_pairs[max_filepairs:]
    
    return file_pairs

# Output as dataframe in .csv file output report
def output_files(dirname, dirdepth, boilerplate, matches, extract_file, file_pairs, output_file):
    df = pd.DataFrame(data=file_pairs, columns=['file1', 'file2', 'max_similarity', 'max_mode'])
    df['max_similarity'] = df['max_similarity'].map(lambda val: "{:.2f}%".format(val * 100))

    # for (itindex, iteration) in enumerate(registry):
    #     df['similarity_' + iteration.shortalias] = []

    num_rows = len(df)
    if num_rows > 0:
        df.index = np.arange(1, num_rows + 1)

        _output_path = pathlib.Path(output_file)
        _output_path.parent.mkdir(exist_ok=True, parents=True)

        args = {
            'dirname': dirname,
            'dirdepth': dirdepth,
            'boilerplate': boilerplate,
            'matches': matches,
            'extract_file': extract_file
        }
        args_str = json.dumps(args, indent=None) + '\n'

        try:
            with open(output_file, 'w') as f:
                f.write(args_str)
            df.to_csv(output_file, mode='a')
        except Exception as e:
            sys.exit(f"Error: could not write to given file {output_file}, error code {e}")

        print(f"Written to {output_file}")
    else:
        print(f"No files were compared.")

#####################################################################################################
#                                              RETURNS                                             #
#####################################################################################################

# Detector
def detector(dirname, dirdepth, max_filepairs, boilerplate, matches, output_file, extract_file):
    registry = list(IterationRegistry.get_registry().values())

    if extract_file == '':
        if dirdepth > 0:
            files = register_lim_walk(matches, dirname, dirdepth)
        elif dirdepth == 0:
            files = register_no_walk(matches, dirname)
        else:
            files = register_walk(matches, dirname)
    else:
        files = register_walk_extract(matches, extract_file, dirname, dirdepth)
    
    boilerplate_tokens = register_walk_boilerplate(boilerplate, registry)
    files = tokenise_files(files, registry)

    file_pairs = compare_files(files, boilerplate_tokens, max_filepairs, registry)

    output_files(dirname, dirdepth, boilerplate, matches, extract_file, file_pairs, output_file)

#####################################################################################################
#                                        MAIN ARGUMENT PARSING                                      #
#####################################################################################################


if __name__ == "__main__":

    # Parse command line arguments
    _cli_parser = argparse.ArgumentParser(
                        prog='similarity_detector_cli.py',
                        description='Pair-wise comparison of files to generate a similarity report',
                        formatter_class=argparse.RawTextHelpFormatter)

    _cli_parser.add_argument('dir', type=str, help='path to directory containing files to be compared', metavar='<dir>')
    _cli_parser.add_argument('-n', '--head', type=int, default=100, help='max number of file-pairs to store,\ndefault = 100', metavar='NUM')
    # _cli_parser.add_argument('-c', '--compress', type=int, default=50, help='compression factor on file fingerprints,\ndefault = 50', metavar='FACTOR')
    _cli_parser.add_argument('-d', '--depth', type=int, default=0, help='depth of folder containing code files,\ndefault = 0 (no sub-folders, code files are directly in the given directory),\ndummy value = -1 (no depth constraints)', metavar='NUM')
    _cli_parser.add_argument('-x', '--extract', type=str, nargs='?', const='submission.tar', default='', help='if the program needs to extract code files from tar file,\ndefault with flag = submission.tar,\ndefault without flag = None', metavar='<file>')
    _cli_parser.add_argument('-m', '--match', nargs='+', default=[], help='name format for the code files,\nexample = \"*.c\",\ndefault = None (match with any file)', metavar=('<file>')) # TODO: add ',\nmatches with file name when depth arg >= 0, otherwise matches with path when depth = -1'
    _cli_parser.add_argument('-b', '--boilerplate', nargs='+', default=[], help='boilerplate code files,\ndefault = None', metavar=('<file>'))
    _cli_parser.add_argument('-o', '--output', type=str, default='', help='name of output csv file,\ndefault = <dir>/.plagiarism/similarity_report.<timestamp>.csv', metavar=('<file>'))

    _cli_args = _cli_parser.parse_args()

    _dirname = _cli_args.dir
    _dirname = os.path.normpath(_dirname)

    _dirdepth = _cli_args.depth
    _max_filepairs = _cli_args.head
    _boilerplate = _cli_args.boilerplate
    _matches = _cli_args.match
    # _compress_factor = _cli_args.compress

    _output_file = _cli_args.output
    if _output_file == '':
        _output_file = datetime.datetime.fromtimestamp(time.time()).strftime('.plagiarism/similarity_report.%Y-%m-%d.%H-%M-%S.csv')
        _output_file = os.path.join(_dirname, _output_file)

    _extract_file = _cli_args.extract
    
    detector(_dirname, _dirdepth, _max_filepairs, _boilerplate, _matches, _output_file, _extract_file)
