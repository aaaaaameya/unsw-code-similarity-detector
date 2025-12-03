#!/usr/bin/env python3
"""
similarity_detector_interface.py
Author: Ameya Deshpande
Updated: 03 December 2025

DEFAULT USAGE:
python3 similarity_detector_interface.py <report>

Python text-user interface run as a point-and-click interface from the
command-line for the similarity detector, used for running the similarity
detection system, and viewing generated reports and relevant files.

EXAMPLE USAGE:
python3 similarity_detector_interface.py path/to/report.csv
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
import curses
import datetime
from enum import Enum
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
header_line = ",file1,file2,max_similarity,max_mode"
all_match_indices = []
display1 = ""
display2 = ""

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

        global all_match_indices
        global display1
        global display2
        
        all_match_indices = []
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
                last_text1_end = tokens1_arr[pos1][0].start
                last_text2_end = tokens2_arr[pos2][0].start

                display = ''
                text1_start = tokens1_arr[pos1][0].start
                text1_end = tokens1_arr[pos1][0].end
                text2_start = tokens2_arr[pos2][0].start
                text2_end = tokens2_arr[pos2][0].end
                for token_pos in range(0,match_len):
                    tokens1_arr[pos1 + token_pos][1] = True # Marked as processed already
                    text1_end = tokens1_arr[pos1 + token_pos][0].end
                    tokens2_arr[pos2 + token_pos][1] = True # Marked as processed already
                    text2_end = tokens2_arr[pos2 + token_pos][0].end
                    display += str(tokens1_arr[pos1 + token_pos][0])

                    if '\n' in display1[last_text1_end:text1_end] or '\n' in display2[last_text2_end:text2_end]:
                        all_match_indices.append([len(all_match_indices), (last_text1_end, text1_end), (last_text2_end, text2_end)])
                        last_text1_end = text1_end
                        last_text2_end = text2_end
                
                if last_text1_end != text1_end and last_text2_end != text2_end:
                    all_match_indices.append([len(all_match_indices), (last_text1_end, text1_end), (last_text2_end, text2_end)])
		
                tile = {
                    'text1_pos': pos1,
                    'text1_start': text1_start,
                    'text1_end': text1_end,
                    'text2_pos': pos2,
                    'text2_start': text2_start,
                    'text2_end': text2_end,
                    'length': match_len,
                    'display': display
                }
                tiles.append(tile)

            if max_match <= self.threshold:
                match_searching = False

	        # Reverse back to original order
        if swapped:
            for index, tile in enumerate(tiles):
                tile['text1_pos'], tile['text2_pos'] = tile['text2_pos'], tile['text1_pos']
            for index in range(len(all_match_indices)):
                all_match_indices[index][1], all_match_indices[index][2] = all_match_indices[index][2], all_match_indices[index][1]
        
        # for tile in tiles:
        #     all_match_indices.append(tile)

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

def add_index(tokens, add_index):
    for token in tokens:
        yield ReducedToken(start = token.start + add_index, end = token.end + add_index, val = token.val)

# Extract one tar compressed submission, and add to the file list
def extract_tar(files, matches, tarpath, tarname, dirmatch = ''):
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
                        textadd = readfile.read() + '\n'
                        text.append((file, textadd.expandtabs(tabsize=4)))
                except FileNotFoundError:
                    sys.exit(f"Error: The file '{full_file}' was not found.")
                except Exception as e:
                    sys.exit(f"An error occurred: {e}")
        
        if not text:
            return files

        current_folder_name = os.path.basename(tarpath)
        files.append((current_folder_name, tuple(text), []))
        # print(f"Registered {current_folder_name}...")
    
    return files

# Walk through a directory, extracting tar files and registering the uncompressed files
def register_walk_extract(matches, extract_file, dirname, dirdepth, dirmatch = ''):
    files = []
    if extract_file != '':
        initial_depth = dirname.count(os.sep)
        
        for current_path, _, filenames in os.walk(dirname):
            current_depth = current_path.count(os.sep) - initial_depth
            current_folder_name = os.path.basename(current_path)
            if dirmatch and current_folder_name != dirmatch:
                continue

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
def register_no_walk(matches, dirname, dirmatch = ''):
    files = []
    for subdir in os.listdir(dirname):
        path_subdir = os.path.join(dirname, subdir)
        if dirmatch and subdir != dirmatch:
            continue

        if os.path.isfile(path_subdir):
            text = []

            if not file_valid_match(path_subdir, matches):
                continue
            
            try:
                with open(path_subdir, 'r', encoding="utf8") as readfile:
                    textadd = readfile.read() + '\n'
                    text.append((path_subdir, textadd.expandtabs(tabsize=4)))
            except FileNotFoundError:
                sys.exit(f"Error: The file '{path_subdir}' was not found.")
            except Exception as e:
                sys.exit(f"An error occurred: {e}")
            
            if not text:
                continue

            files.append((subdir, tuple(text), []))
            # print(f"Registered {subdir}...")
    return files

# Walk through layers of a directory, registering the subfolders at the specified depth as separate submissions
def register_lim_walk(matches, dirname, dirdepth, dirmatch = ''):
    files = []
    initial_depth = dirname.count(os.sep)
    
    for current_path, _, filenames in os.walk(dirname):
        current_depth = current_path.count(os.sep) - initial_depth
        current_folder_name = os.path.basename(current_path)
        if dirmatch and current_folder_name != dirmatch:
            continue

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
                        textadd = readfile.read() + '\n'
                        text.append((file, textadd.expandtabs(tabsize=4)))
                except FileNotFoundError:
                    sys.exit(f"Error: The file '{filepath}' was not found.")
                except Exception as e:
                    sys.exit(f"An error occurred: {e}")
            
            if not text:
                continue
            
            current_folder_name = os.path.basename(current_path)
            files.append((current_folder_name, tuple(text), []))
            # print(f"Registered {current_folder_name}...")
    return files

# Walk through layers of a directory, registering the subfolders at any depth as separate submissions
def register_walk(matches, dirname, dirmatch = ''):
    files = []
    for current_path, _, filenames in os.walk(dirname):
        text = []
        current_folder_name = os.path.basename(current_path)
        if dirmatch and current_folder_name != dirmatch:
            continue

        for file in filenames:
            if not file_valid_match(file, matches):
                continue

            filepath = os.path.join(current_path, file)
            try:
                with open(filepath, 'r', encoding="utf8") as readfile:
                    textadd = readfile.read() + '\n'
                    text.append((file, textadd.expandtabs(tabsize=4)))

            except FileNotFoundError:
                sys.exit(f"Error: The file '{filepath}' was not found.")
            except Exception as e:
                sys.exit(f"An error occurred: {e}")
            
        if not text:
            continue
        
        current_folder_name = os.path.basename(current_path)
        files.append((current_folder_name, tuple(text), []))
        # print(f"Registered {file}...")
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
                tokens = add_index(tokens, (token_list[-1].end if token_list else 0))
                for reducer in iteration.reducers:
                    tokens = reducer.reduce(tokens)
                token_list.extend(tokens)
            file[2].append(tuple(token_list))
        # print(f"Processed {file[0]}")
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
                    textadd = readfile.read() + '\n'
                    boilerplate_text.append((bp_dirname, textadd.expandtabs(tabsize=4)))
            except FileNotFoundError:
                sys.exit(f"Error: boilerplate file '{bp_dirname}' was not found.")
            except Exception as e:
                sys.exit(f"An error occurred: {e}")
                
            # print(f"Registered boilerplate file {bp_dirname}...")
        elif os.path.isdir(bp_dirname):
            for current_path, _, filenames in os.walk(bp_dirname):
                for file in filenames:
                    full_file = os.path.join(current_path, file)
                    try:
                        with open(full_file, 'r', encoding="utf8") as readfile:
                            textadd = readfile.read() + '\n'
                            boilerplate_text.append((file, textadd.expandtabs(tabsize=4)))
                    except FileNotFoundError:
                        sys.exit(f"Error: The file '{full_file}' was not found.")
                    except Exception as e:
                        sys.exit(f"An error occurred: {e}")
            
                    # print(f"Registered boilerplate file {file}...")
        
    if not boilerplate_text:
        return boilerplate_tokens

    for (itindex, iteration) in enumerate(registry):
        token_list = []
        for text in boilerplate_text:
            lexer = get_lexer(text[0], text[1])
            tokens = get_token_generator(lexer, text[1])

            for preprocessor in iteration.preprocessors:
                tokens = preprocessor(tokens)
            tokens = add_index(tokens, (token_list[-1].end if token_list else 0))
            for reducer in iteration.reducers:
                tokens = reducer.reduce(tokens)
            token_list.extend(tokens)

            num_tokens = len(token_list)
            for i in range(0, num_tokens - _match_factor + 1):
                boilerplate_tokens[itindex].add(tuple(tok.val for tok in token_list[i:i+_match_factor]))
    
    # print(f"Processed all boilerplate files\n")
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
            # print(f"Checked {file1[0]} against {file2[0]} with a score of {score_fmt}...")

    file_pairs.sort(key=lambda x: x[2], reverse=True)

    if len(file_pairs) > max_filepairs:
        del file_pairs[max_filepairs:]
    
    return file_pairs

# Output as dataframe in .csv file output report
def output_files(file_pairs, output_file):
    df = pd.DataFrame(data=file_pairs, columns=['file1', 'file2', 'max_similarity', 'max_mode'])
    df['max_similarity'] = df['max_similarity'].map(lambda val: "{:.2f}%".format(val * 100))

    # for (itindex, iteration) in enumerate(registry):
    #     df['similarity_' + iteration.shortalias] = []

    num_rows = len(df)
    if num_rows > 0:
        df.index = np.arange(1, num_rows + 1)

        _output_path = pathlib.Path(output_file)
        _output_path.parent.mkdir(exist_ok=True, parents=True)

        try:
            df.to_csv(output_file)
        except Exception as e:
            sys.exit(f"Error: could not write to given file {output_file}, error code {e}")

        # print(f"Written to {output_file}")
    # else:
        # print(f"No files were compared.")

#####################################################################################################
#                                              RETURNS                                              #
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

    output_files(file_pairs, output_file)

def display(dirname, dir1, dir2, dirdepth, boilerplate, matches, extract_file):
    if extract_file == '':
        if dirdepth > 0:
            file1 = register_lim_walk(matches, dirname, dirdepth, dirmatch=dir1)
            file2 = register_lim_walk(matches, dirname, dirdepth, dirmatch=dir2)
        elif dirdepth == 0:
            file1 = register_no_walk(matches, dirname, dirmatch=dir1)
            file2 = register_no_walk(matches, dirname, dirmatch=dir2)
        else:
            file1 = register_walk(matches, dirname, dirmatch=dir1)
            file2 = register_walk(matches, dirname, dirmatch=dir2)
    else:
        file1 = register_walk_extract(matches, extract_file, dirname, dirdepth, dirmatch=dir1)
        file2 = register_walk_extract(matches, extract_file, dirname, dirdepth, dirmatch=dir2)
    
    if (not file1) or (not file2):
        return ((file1[0][1] if file1 else (), file2[0][1] if file2 else ()), [])
    
    class display_iterator(Iteration):
        default = False
        alias = 'Display'
        shortalias = 'codeDisplay'
        preprocessors = [remove_whitespace,
                        remove_comments,
                        normalise_identifiers,
                        normalise_types,
                        normalise_string_literals,
                        normalise_numeric_literals]
        reducers = [token_to_tuple(append_type=False)]
        comparator = greedy_string_tiling(threshold=_match_factor)
    
    files = tokenise_files([file1[0], file2[0]], [display_iterator])
    boilerplate_tokens = register_walk_boilerplate(boilerplate, [display_iterator])

    global display1
    global display2

    display1 = "".join([text[1] for text in file1[0][1]])
    display2 = "".join([text[1] for text in file2[0][1]])
    _ = compare_files(files, boilerplate_tokens, 1, [display_iterator])

    current_match_indices = all_match_indices

    return ((file1[0][1], file2[0][1]), current_match_indices)



    
    



####################################################################################################
#                                               INIT                                               #
####################################################################################################

# Current screen
class Screen(Enum):
    MENU = 0
    REPORT = 1
    FILES = 2
    NONE = -1

####################################################################################################
#                                             INTERFACE                                            #
####################################################################################################

def main(stdscr, filename, current_screen):
    # Initialise curses
    curses.curs_set(0) # Hide cursor
    curses.mousemask(curses.ALL_MOUSE_EVENTS | curses.REPORT_MOUSE_POSITION)
    # stdscr.timeout(100) # Wait up to 100ms for input (prevents constant refresh)
    
    # Initialise colors
    curses.start_color()
    curses.init_pair(1, curses.COLOR_WHITE, curses.COLOR_CYAN)      # Highlight color
    # curses.init_pair(2, curses.COLOR_BLACK, curses.COLOR_YELLOW)  # Highlight color
    # curses.init_pair(3, curses.COLOR_WHITE, curses.COLOR_BLACK)   # Normal color

    needs_init = True
    message = f""
    closed_report = False

    # Opened report stats
    top_line = 1
    hover_line = -1
    dirname = ''
    dirdepth = -1
    boilerplate = []
    matches = []
    extract_file = ''

    # Opened files stats
    dir1 = ''
    dir2 = ''

    # Start the draw loop
    while True:
        match current_screen:

####################################################################################################
#                                              REPORT                                              #
####################################################################################################

            case Screen.REPORT: # Reading a generated report
                # Initialise report
                if needs_init:
                    try:
                        with open(filename, 'r') as f:
                            lines = f.readlines()
                    except FileNotFoundError:
                        current_screen = Screen.MENU
                        needs_init = True
                        closed_report = False
                        message = f"Error: File '{filename}' not found."
                        continue
        
                    # Variables for scrolling
                    scroll_limit_top = 1
                    num_file_lines = len(lines)
                    
                    if num_file_lines < 1 or lines[1].rstrip('\n') != header_line:
                        current_screen = Screen.MENU
                        needs_init = True
                        message = f"Error: File '{filename}' is not a .csv file specially formatted for the detector."
                        continue
                    if top_line < scroll_limit_top:
                        top_line = scroll_limit_top
                    
                    try:
                        report_args = json.loads(lines[0].strip())
                        dirname = report_args['dirname']
                        dirdepth = report_args['dirdepth']
                        boilerplate = report_args['boilerplate']
                        matches = report_args['matches']
                        extract_file = report_args['extract_file']
                    except:
                        current_screen = Screen.MENU
                        needs_init = True
                        message = f"Error: File '{filename}' is not a .csv file specially formatted for the detector."
                        continue

                    # Variables for offset
                    border_voffset_top = 1
                    border_voffset_bottom = 1
                    border_hoffset_left = 1
                    border_hoffset_right = 1
                    title_voffset = 2
                    status_voffset = 2

                    back_button_pressed = False
                    view_button_pressed = False

                    needs_init = False

                # Draw screen
                stdscr.erase()
                height, width = stdscr.getmaxyx()
                width -= (border_hoffset_left + border_hoffset_right)
                height -= (border_voffset_top + border_voffset_bottom)

                num_shown_lines = height - title_voffset - status_voffset
            
                # Display file lines
                for i in range(min(num_file_lines, num_shown_lines)):
                    line_idx = top_line + i
                    if line_idx >= len(lines):
                        break
                    
                    line = lines[line_idx].rstrip('\n')
                    if len(line) > width:
                        line = line[:width]
                    
                    # Highlight if hovering
                    if line_idx == hover_line:
                        stdscr.attron(curses.A_REVERSE)
                        stdscr.addstr(i + title_voffset + border_voffset_top, border_hoffset_left, line)
                        stdscr.attroff(curses.A_REVERSE)
                    else:
                        stdscr.addstr(i + title_voffset + border_voffset_top, border_hoffset_left, line)
            
                # Border lines around the screen
                stdscr.border(
                    curses.ACS_VLINE, curses.ACS_VLINE,
                    curses.ACS_HLINE, curses.ACS_HLINE,
                    curses.ACS_ULCORNER, curses.ACS_URCORNER,
                    curses.ACS_LLCORNER, curses.ACS_LRCORNER
                )

                # Back button
                back = f" < Menu/Q "
                if back_button_pressed:
                    stdscr.attron(curses.A_REVERSE)
                    stdscr.addstr(border_voffset_top, border_hoffset_left, back)
                    stdscr.attroff(curses.A_REVERSE)
                else:
                    stdscr.addstr(border_voffset_top, border_hoffset_left, back)
                stdscr.addstr(border_voffset_top, border_hoffset_left + len(back), "|")

                # Title line
                title = f" File: {filename} | Lines {top_line}-{top_line + num_shown_lines - 1}/{num_file_lines - 1}"
                stdscr.addstr(border_voffset_top, border_hoffset_left + len(back) + 1, title[:width - len(back) - 1]) # File info
                stdscr.addstr(border_voffset_top + 1, border_hoffset_left, "—" * width) # Title delimiter

                # Status line
                line_str = lines[hover_line] if hover_line != -1 else ""
                status = f"Selected pair: {line_str}"
                view = f" View > "
                stdscr.addstr(border_voffset_top + height - status_voffset, border_hoffset_left, "—" * width) # Status delimiter
                if hover_line != -1:
                    stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left, status[:width - len(view) - 1]) # Status info
                else:
                    stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left, status[:width]) # Status info
                
                # View button
                if hover_line != -1:
                    stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left + width - len(view) - 1, "|")
                    if view_button_pressed:
                        stdscr.attron(curses.A_REVERSE)
                        stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left + width - len(view), view)
                        stdscr.attroff(curses.A_REVERSE)
                    else:
                        stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left + width - len(view), view)

                stdscr.refresh()
                
                # Handle input
                key = stdscr.getch()
                
                if key == -1:  # No input (timeout)
                    continue
                elif key == ord('q') or key == ord('Q'):
                    current_screen = Screen.MENU
                    needs_init = True
                    closed_report = True
                    message = f"Exited report {filename}"
                    continue
                elif key == ord('\n') or key == ord('\r'):
                    if hover_line != -1:
                        current_screen = Screen.FILES
                        needs_init = True
                        dir1 = lines[hover_line].split(',')[1].strip()
                        dir2 = lines[hover_line].split(',')[2].strip()
                        continue
                elif key == curses.KEY_MOUSE:
                    try:
                        _, mx, my, _, bstate = curses.getmouse()

                        # Scroll up and down respectively
                        if bstate & curses.BUTTON4_PRESSED and top_line > scroll_limit_top:
                            top_line -= 1
                        elif bstate & curses.BUTTON5_PRESSED and top_line < num_file_lines - num_shown_lines:
                            top_line += 1

                        if bstate & curses.BUTTON1_PRESSED:
                            # Pressed back button
                            if border_voffset_top == my and border_hoffset_left <= mx < border_hoffset_left + len(back):
                                back_button_pressed = True
                            else:
                                back_button_pressed = False
                            
                            # Pressed reopen button
                            if border_voffset_top + height - status_voffset + 1 == my and border_hoffset_left + width - len(view) <= mx < border_hoffset_left + width and hover_line != -1:
                                view_button_pressed = True
                            else:
                                view_button_pressed = False
                            
                            # Update hover line based on mouse position on click
                            if border_voffset_top + title_voffset <= my < border_voffset_top + title_voffset + num_shown_lines and (top_line != scroll_limit_top or border_voffset_top + title_voffset < my):
                                old_hover = hover_line
                                hover_line = top_line + (my - title_voffset - border_voffset_top)
                                if hover_line >= len(lines):
                                    hover_line = -1
                                    view_button_pressed = False
                                if old_hover == hover_line:
                                    hover_line = -1
                                    view_button_pressed = False
                        elif bstate & curses.BUTTON1_RELEASED:
                            # Clicked back button
                            if border_voffset_top == my and border_hoffset_left <= mx < border_hoffset_left + len(back):
                                if back_button_pressed:
                                    current_screen = Screen.MENU
                                    needs_init = True
                                    closed_report = True
                                    message = f"Exited report {filename}"
                                    continue
                            
                            # Clicked view button
                            if border_voffset_top + height - status_voffset + 1 == my and border_hoffset_left + width - len(view) <= mx < border_hoffset_left + width and hover_line != -1:
                                if view_button_pressed:
                                    current_screen = Screen.FILES
                                    needs_init = True
                                    dir1 = lines[hover_line].split(',')[1].strip()
                                    dir2 = lines[hover_line].split(',')[2].strip()
                                    continue
                            
                            back_button_pressed = False
                            view_button_pressed = False

                    except curses.error:
                        pass
                elif key == curses.KEY_UP and top_line > scroll_limit_top:
                    top_line -= 1
                elif key == curses.KEY_DOWN and top_line < num_file_lines - num_shown_lines:
                    top_line += 1

####################################################################################################
#                                               MENU                                               #
####################################################################################################

            case Screen.MENU: # Main menu for selecting screens
                # Initialise menu
                if needs_init:
                    # Variables for scrolling
                    top_line = 0

                    # Variables for offset
                    border_voffset_top = 1
                    border_voffset_bottom = 1
                    border_hoffset_left = 1
                    border_hoffset_right = 1
                    title_voffset = 2
                    status_voffset = 2

                    back_button_pressed = False
                    reopen_button_pressed = False

                    needs_init = False

                # Draw screen
                stdscr.erase()
                height, width = stdscr.getmaxyx()
                width -= (border_hoffset_left + border_hoffset_right)
                height -= (border_voffset_top + border_voffset_bottom)
            
                # Border lines around the screen
                stdscr.border(
                    curses.ACS_VLINE, curses.ACS_VLINE,
                    curses.ACS_HLINE, curses.ACS_HLINE,
                    curses.ACS_ULCORNER, curses.ACS_URCORNER,
                    curses.ACS_LLCORNER, curses.ACS_LRCORNER
                )

                # Back button
                back = f" < Exit/Q "
                if back_button_pressed:
                    stdscr.attron(curses.A_REVERSE)
                    stdscr.addstr(border_voffset_top, border_hoffset_left, back)
                    stdscr.attroff(curses.A_REVERSE)
                else:
                    stdscr.addstr(border_voffset_top, border_hoffset_left, back)
                stdscr.addstr(border_voffset_top, border_hoffset_left + len(back), "|")

                # Title line
                title = f" Plagiarism Detector"
                stdscr.addstr(border_voffset_top, border_hoffset_left + len(back) + 1, title[:width - len(back) - 1]) # Title info
                stdscr.addstr(border_voffset_top + 1, border_hoffset_left, "—" * width) # Title delimiter

                # Status line
                status = message
                reopen = f" Reopen > "
                stdscr.addstr(border_voffset_top + height - status_voffset, border_hoffset_left, "—" * width) # Status delimiter
                if closed_report:
                    stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left, status[:width - len(reopen) - 1]) # Status info
                else:
                    stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left, status[:width]) # Status info

                # Reopen button
                if closed_report:
                    stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left + width - len(reopen) - 1, "|")
                    if reopen_button_pressed:
                        stdscr.attron(curses.A_REVERSE)
                        stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left + width - len(reopen), reopen)
                        stdscr.attroff(curses.A_REVERSE)
                    else:
                        stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left + width - len(reopen), reopen)
                
                stdscr.refresh()
                
                # Handle input
                key = stdscr.getch()
                
                if key == -1:  # No input (timeout)
                    continue
                elif key == ord('q') or key == ord('Q'):
                    break
                elif key == ord('\n') or key == ord('\r'):
                    if closed_report:
                        current_screen = Screen.REPORT
                        needs_init = True
                        closed_report = False
                        message = f""
                        continue
                elif key == curses.KEY_MOUSE:
                    try:
                        _, mx, my, _, bstate = curses.getmouse()

                        if bstate & curses.BUTTON1_PRESSED:
                            # Pressed back button
                            if border_voffset_top == my and border_hoffset_left <= mx < border_hoffset_left + len(back):
                                back_button_pressed = True
                            else:
                                back_button_pressed = False
                            
                            # Pressed reopen button
                            if border_voffset_top + height - status_voffset + 1 == my and border_hoffset_left + width - len(reopen) <= mx < border_hoffset_left + width and closed_report:
                                reopen_button_pressed = True
                            else:
                                view_button_pressed = False
                            
                        elif bstate & curses.BUTTON1_RELEASED:
                            # Clicked back button
                            if border_voffset_top == my and border_hoffset_left <= mx < border_hoffset_left + len(back):
                                if back_button_pressed:
                                    break
                            
                            # Clicked reopen button
                            if border_voffset_top + height - status_voffset + 1 == my and border_hoffset_left + width - len(reopen) <= mx < border_hoffset_left + width and closed_report:
                                if reopen_button_pressed:
                                    current_screen = Screen.REPORT
                                    needs_init = True
                                    closed_report = False
                                    message = f""
                                    continue
                            
                            back_button_pressed = False
                            reopen_button_pressed = False

                    except curses.error:
                        pass

####################################################################################################
#                                              FILES                                               #
####################################################################################################

            case Screen.FILES: # Displaying two files side-by-side
                # Initialise files
                if needs_init:

                    # Variables for offset
                    border_voffset_top = 1
                    border_voffset_bottom = 1
                    border_hoffset_left = 1
                    border_hoffset_right = 1
                    title_voffset = 2
                    dir_voffset = 2
                    file_voffset = 2
                    divider_hoffset = 1

                    back_button_pressed = False
                    selected_section = -1

                    # First-time draw while it is initialising
                    stdscr.erase()
                    height, width = stdscr.getmaxyx()
                    width -= (border_hoffset_left + border_hoffset_right)
                    height -= (border_voffset_top + border_voffset_bottom)

                    width_left = ((width + 1) // 2) - 1
                    width_right = width // 2

                    num_shown_lines = height - title_voffset - dir_voffset - file_voffset
                
                    # Border lines around the screen
                    stdscr.border(
                        curses.ACS_VLINE, curses.ACS_VLINE,
                        curses.ACS_HLINE, curses.ACS_HLINE,
                        curses.ACS_ULCORNER, curses.ACS_URCORNER,
                        curses.ACS_LLCORNER, curses.ACS_LRCORNER
                    )
                    
                    stdscr.addstr(border_voffset_top + title_voffset - 1, border_hoffset_left, f"—" * width)
                    
                    stdscr.addstr(border_voffset_top + title_voffset, border_hoffset_left, f"Loading {dir1}..."[:width_left])
                    stdscr.addstr(border_voffset_top + title_voffset, border_hoffset_left + width_left + divider_hoffset, f"Loading {dir2}..."[:width_right])
                    stdscr.addstr(border_voffset_top + title_voffset + dir_voffset - 1, border_hoffset_left, f"—" * width)

                    stdscr.addstr(border_voffset_top + title_voffset + dir_voffset + file_voffset - 1, border_hoffset_left, f"—" * width)

                    for i in range(height):
                        stdscr.addstr(border_voffset_top + i, border_hoffset_left + width_left, '|')

                    stdscr.refresh()

                    ((files1, files2), current_matches) = display(dirname, dir1, dir2, dirdepth, boilerplate, matches, extract_file)
                    current_matches1 = sorted(current_matches, key = lambda tile: tile[1][0])
                    current_matches2 = sorted(current_matches, key = lambda tile: tile[2][0])

                    if files1 == ():
                        text1 = [("Not found", 0, '', False, [(-1, 0, 10)])]
                    else:
                        text1 = []
                        start = 0
                        match_index = 0
                        for file in files1:
                            text = file[1][:-1].split('\n')
                            for i, line in enumerate(text):
                                if i == len(text) - 1:
                                    text1.append((line, start, file[0], True, []))
                                else:
                                    text1.append((line, start, file[0], False, []))
                                
                                curr = start
                                while match_index < len(current_matches1):
                                    if curr >= start + len(line) + 1:
                                        break
                                    elif current_matches1[match_index][1][1] <= start:
                                        match_index += 1
                                    elif start + len(line) + 1 <= current_matches1[match_index][1][0]:
                                        text1[-1][4].append((-1, curr, start + len(line) + 1))
                                        curr = start + len(line) + 1
                                    else:
                                        if current_matches1[match_index][1][0] <= start:
                                            if start + len(line) + 1 <= current_matches1[match_index][1][1]:
                                                text1[-1][4].append((current_matches1[match_index][0], curr, start + len(line) + 1))
                                                curr = start + len(line) + 1
                                            else:
                                                text1[-1][4].append((current_matches1[match_index][0], curr, current_matches1[match_index][1][1]))
                                                curr = current_matches1[match_index][1][1]
                                        else:
                                            if curr < current_matches1[match_index][1][0]:
                                                text1[-1][4].append((-1, curr, current_matches1[match_index][1][0]))
                                                curr = current_matches1[match_index][1][0]
                                            if start + len(line) + 1 <= current_matches1[match_index][1][1]:
                                                text1[-1][4].append((current_matches1[match_index][0], curr, start + len(line) + 1))
                                                curr = start + len(line) + 1
                                            else:
                                                text1[-1][4].append((current_matches1[match_index][0], curr, current_matches1[match_index][1][1]))
                                                curr = current_matches1[match_index][1][1]

                                        if current_matches1[match_index][1][1] <= start + len(line) + 1:
                                            match_index += 1
                                if curr < start + len(line) + 1 and match_index < len(current_matches1):
                                    text1[-1][4].append((current_matches1[match_index][0], curr, start + len(line) + 1))
                                else:
                                    text1[-1][4].append((-1, curr, start + len(line) + 1))
                                curr = start + len(line) + 1
                                start += len(line) + 1
                                    
                    if files2 == ():
                        text2 = [("Not found", 0, '', False, [(-1, 0, 10)])]
                    else:
                        text2 = []
                        start = 0
                        match_index = 0
                        for file in files2:
                            text = file[1][:-1].split('\n')
                            for i, line in enumerate(text):
                                if i == len(text) - 1:
                                    text2.append((line, start, file[0], True, []))
                                else:
                                    text2.append((line, start, file[0], False, []))
                                
                                curr = start
                                while match_index < len(current_matches2):
                                    if curr >= start + len(line) + 1:
                                        break
                                    elif current_matches2[match_index][2][1] <= start:
                                        match_index += 1
                                    elif start + len(line) + 1 <= current_matches2[match_index][2][0]:
                                        text2[-1][4].append((-1, curr, start + len(line) + 1))
                                        curr = start + len(line) + 1
                                    else:
                                        if current_matches2[match_index][2][0] <= start:
                                            if start + len(line) + 1 <= current_matches2[match_index][2][1]:
                                                text2[-1][4].append((current_matches2[match_index][0], curr, start + len(line) + 1))
                                                curr = start + len(line) + 1
                                            else:
                                                text2[-1][4].append((current_matches2[match_index][0], curr, current_matches2[match_index][2][1]))
                                                curr = current_matches2[match_index][2][1]
                                        else:
                                            if curr < current_matches2[match_index][2][0]:
                                                text2[-1][4].append((-1, curr, current_matches2[match_index][2][0]))
                                                curr = current_matches2[match_index][2][0]
                                            if start + len(line) + 1 <= current_matches2[match_index][2][1]:
                                                text2[-1][4].append((current_matches2[match_index][0], curr, start + len(line) + 1))
                                                curr = start + len(line) + 1
                                            else:
                                                text2[-1][4].append((current_matches2[match_index][0], curr, current_matches2[match_index][2][1]))
                                                curr = current_matches2[match_index][2][1]
                                        
                                        if current_matches2[match_index][2][1] <= start + len(line) + 1:
                                            match_index += 1
                                if curr < start + len(line) + 1 and match_index < len(current_matches2):
                                    text2[-1][4].append((current_matches2[match_index][0], curr, start + len(line) + 1))
                                else:
                                    text2[-1][4].append((-1, curr, start + len(line) + 1))
                                curr = start + len(line) + 1
                                start += len(line) + 1
                    
                    # curses.endwin()
                    try:
                        with open('test.txt', 'w') as f:
                            for i in text1:
                                f.write(str(i) + '\n')
                            f.write('\n' * 50)
                            for i in current_matches1:
                                f.write(str(i) + '\n')
                            f.write('\n' * 200)
                            for i in text2:
                                f.write(str(i) + '\n')
                            f.write('\n' * 50)
                            for i in current_matches2:
                                f.write(str(i) + '\n')
                            f.write('\n' * 50)
                            for i in current_matches:
                                f.write(str(i) + '\n')
                    except Exception as e:
                        sys.exit(f"Error: could not write to given file test.txt, error code {e}")
                    
                    # break

                    top_line1 = 0
                    top_line2 = 0

                    needs_init = False

                # Draw screen
                stdscr.erase()
                height, width = stdscr.getmaxyx()
                width -= (border_hoffset_left + border_hoffset_right)
                height -= (border_voffset_top + border_voffset_bottom)

                width_left = ((width + 1) // 2) - 1
                width_right = width // 2

                num_shown_lines = height - title_voffset
                
                stdscr.addstr(border_voffset_top + title_voffset - 1, border_hoffset_left, f"—" * width)

                stdscr.addstr(border_voffset_top + title_voffset, border_hoffset_left, dir1[:width_left])
                stdscr.addstr(border_voffset_top + title_voffset, border_hoffset_left + width_left + divider_hoffset, dir2[:width_right])
                stdscr.addstr(border_voffset_top + title_voffset + dir_voffset - 1, border_hoffset_left, f"—" * width)

                stdscr.addstr(border_voffset_top + title_voffset + dir_voffset, border_hoffset_left, text1[top_line1][2][:width_left])
                stdscr.addstr(border_voffset_top + title_voffset + dir_voffset, border_hoffset_left + width_left + divider_hoffset, text2[top_line2][2][:width_right])
                stdscr.addstr(border_voffset_top + title_voffset + dir_voffset + file_voffset - 1, border_hoffset_left, f"—" * width)

                for i in range(height):
                    stdscr.addstr(border_voffset_top + i, border_hoffset_left + width_left, '|')

                num_shown_lines = height - title_voffset - dir_voffset - file_voffset
            
                # Display file lines
                for i in range(min(len(text1), num_shown_lines)):
                    line_idx = top_line1 + i
                    if line_idx >= len(text1):
                        break

                    line = text1[line_idx][0]
                    for n, interval in enumerate(text1[line_idx][4]):
                        line_start = interval[1] - text1[line_idx][1]
                        if width_left <= line_start:
                            break
                        line_end = min(width_left, interval[2] - text1[line_idx][1] + (-1 if n == len(text1[line_idx][4]) - 1 else 0))

                        if interval[0] != -1 and interval[0] != selected_section:
                            stdscr.attron(curses.A_REVERSE)
                        if interval[0] != -1 and interval[0] == selected_section:
                            stdscr.attron(curses.color_pair(1))
                        if text1[line_idx][3]:
                            stdscr.addstr(border_voffset_top + title_voffset + dir_voffset + file_voffset + i, border_hoffset_left + line_start, line[line_start:line_end].ljust(width_left), curses.A_UNDERLINE)
                        else:
                            stdscr.addstr(border_voffset_top + title_voffset + dir_voffset + file_voffset + i, border_hoffset_left + line_start, line[line_start:line_end])
                        if interval[0] != -1 and interval[0] != selected_section:
                            stdscr.attroff(curses.A_REVERSE)
                        if interval[0] != -1 and interval[0] == selected_section:
                            stdscr.attroff(curses.color_pair(1))

                for i in range(min(len(text2), num_shown_lines)):
                    line_idx = top_line2 + i
                    if line_idx >= len(text2):
                        break

                    line = text2[line_idx][0]
                    for n, interval in enumerate(text2[line_idx][4]):
                        line_start = interval[1] - text2[line_idx][1]
                        if width_right <= line_start:
                            break
                        line_end = min(width_right, interval[2] - text2[line_idx][1] + (-1 if n == len(text2[line_idx][4]) - 1 else 0))

                        if interval[0] != -1 and interval[0] != selected_section:
                            stdscr.attron(curses.A_REVERSE)
                        if interval[0] != -1 and interval[0] == selected_section:
                            stdscr.attron(curses.color_pair(1))
                        if text2[line_idx][3]:
                            stdscr.addstr(border_voffset_top + title_voffset + dir_voffset + file_voffset + i, border_hoffset_left + width_left + divider_hoffset + line_start, line[line_start:line_end].ljust(width_right), curses.A_UNDERLINE)
                        else:
                            stdscr.addstr(border_voffset_top + title_voffset + dir_voffset + file_voffset + i, border_hoffset_left + width_left + divider_hoffset + line_start, line[line_start:line_end])
                        if interval[0] != -1 and interval[0] != selected_section:
                            stdscr.attroff(curses.A_REVERSE)
                        if interval[0] != -1 and interval[0] == selected_section:
                            stdscr.attroff(curses.color_pair(1))
            
                # Border lines around the screen
                stdscr.border(
                    curses.ACS_VLINE, curses.ACS_VLINE,
                    curses.ACS_HLINE, curses.ACS_HLINE,
                    curses.ACS_ULCORNER, curses.ACS_URCORNER,
                    curses.ACS_LLCORNER, curses.ACS_LRCORNER
                )

                # Back button
                back = f" < Menu/Q "
                if back_button_pressed:
                    stdscr.attron(curses.A_REVERSE)
                    stdscr.addstr(border_voffset_top, border_hoffset_left, back)
                    stdscr.attroff(curses.A_REVERSE)
                else:
                    stdscr.addstr(border_voffset_top, border_hoffset_left, back)
                stdscr.addstr(border_voffset_top, border_hoffset_left + len(back), "|")

                stdscr.refresh()
                
                # Handle input
                key = stdscr.getch()
                
                if key == -1:  # No input (timeout)
                    continue
                elif key == ord('q') or key == ord('Q'):
                    current_screen = Screen.REPORT
                    needs_init = True
                    dir1 = ''
                    dir2 = ''
                    continue
                elif key == curses.KEY_MOUSE:
                    try:
                        _, mx, my, _, bstate = curses.getmouse()

                        # Scroll up and down respectively
                        if bstate & curses.BUTTON4_PRESSED:
                            if border_hoffset_left <= mx < border_hoffset_left + width_left and top_line1 > 0:
                                top_line1 -= 1
                            elif border_hoffset_left + width_left + divider_hoffset <= mx < border_hoffset_left + width and top_line2 > 0:
                                top_line2 -= 1
                        elif bstate & curses.BUTTON5_PRESSED:
                            if border_hoffset_left <= mx < border_hoffset_left + width_left and top_line1 < len(text1) - num_shown_lines:
                                top_line1 += 1
                            elif border_hoffset_left + width_left + divider_hoffset <= mx < border_hoffset_left + width and top_line2 < len(text2) - num_shown_lines:
                                top_line2 += 1

                        if bstate & curses.BUTTON1_PRESSED:
                            # Pressed back button
                            if border_voffset_top == my and border_hoffset_left <= mx < border_hoffset_left + len(back):
                                back_button_pressed = True
                            else:
                                back_button_pressed = False
                            if border_voffset_top + title_voffset + dir_voffset + file_voffset <= my < border_voffset_top + height:
                                if border_hoffset_left <= mx < border_hoffset_left + width_left:
                                    line_idx = top_line1 + (my - (border_voffset_top + title_voffset + dir_voffset + file_voffset))
                                    for n, interval in enumerate(text1[line_idx][4]):
                                        if interval[0] == -1:
                                            continue
                                        line_start = interval[1] - text1[line_idx][1]
                                        line_end = interval[2] - text1[line_idx][1] + (-1 if n == len(text1[line_idx][4]) - 1 else 0)
                                        if line_start <= (mx - border_hoffset_left) < line_end:
                                            selected_section = interval[0]

                                            cindex = 0
                                            for ci in range(len(current_matches)):
                                                if current_matches[ci][0] == selected_section:
                                                    cindex = ci
                                                    break

                                            for line_idx2 in range(1, len(text2)):
                                                if current_matches[cindex][2][0] < text2[line_idx2][1]:
                                                    top_line2 = min(max(line_idx2 - 1 - (my - (border_voffset_top + title_voffset + dir_voffset + file_voffset)), 0), len(text2) - 1)
                                                    break
                                            break
                                    
                                elif border_hoffset_left + width_left + divider_hoffset <= mx < border_hoffset_left + width:
                                    line_idx = top_line2 + (my - (border_voffset_top + title_voffset + dir_voffset + file_voffset))
                                    for n, interval in enumerate(text2[line_idx][4]):
                                        if interval[0] == -1:
                                            continue
                                        line_start = interval[1] - text2[line_idx][1]
                                        line_end = interval[2] - text2[line_idx][1] + (-1 if n == len(text2[line_idx][4]) - 1 else 0)
                                        if line_start <= (mx - border_hoffset_left - width_left - divider_hoffset) < line_end:
                                            selected_section = interval[0]

                                            cindex = 0
                                            for ci in range(len(current_matches)):
                                                if current_matches[ci][0] == selected_section:
                                                    cindex = ci
                                                    break

                                            for line_idx1 in range(1, len(text1)):
                                                if current_matches[cindex][1][0] < text1[line_idx1][1]:
                                                    top_line1 = min(max(line_idx1 - 1 - (my - (border_voffset_top + title_voffset + dir_voffset + file_voffset)), 0), len(text1) - 1)
                                                    break
                                            break
                            
                        elif bstate & curses.BUTTON1_RELEASED:
                            # Clicked back button
                            if border_voffset_top == my and border_hoffset_left <= mx < border_hoffset_left + len(back):
                                if back_button_pressed:
                                    current_screen = Screen.REPORT
                                    needs_init = True
                                    dir1 = ''
                                    dir2 = ''
                                    continue
                            
                            back_button_pressed = False

                    except curses.error:
                        pass
                # elif key == curses.KEY_UP and top_line > scroll_limit_top:
                #     top_line -= 1
                # elif key == curses.KEY_DOWN and top_line < num_file_lines - num_shown_lines:
                #     top_line += 1

####################################################################################################
#                                               NONE                                               #
####################################################################################################

            case Screen.NONE: # Error screen
                # Initialise error screen
                if needs_init:
                    # Variables for offset
                    border_voffset_top = 1
                    border_voffset_bottom = 1
                    border_hoffset_left = 1
                    border_hoffset_right = 1
                    title_voffset = 2
                    status_voffset = 2

                    back_button_pressed = False

                    needs_init = False

                # Draw screen
                stdscr.erase()
                height, width = stdscr.getmaxyx()
                width -= (border_hoffset_left + border_hoffset_right)
                height -= (border_voffset_top + border_voffset_bottom)
            
                # Border lines around the screen
                stdscr.border(
                    curses.ACS_VLINE, curses.ACS_VLINE,
                    curses.ACS_HLINE, curses.ACS_HLINE,
                    curses.ACS_ULCORNER, curses.ACS_URCORNER,
                    curses.ACS_LLCORNER, curses.ACS_LRCORNER
                )

                # Back button
                back = f" < Quit/Q "
                if back_button_pressed:
                    stdscr.attron(curses.A_REVERSE)
                    stdscr.addstr(border_voffset_top, border_hoffset_left, back)
                    stdscr.attroff(curses.A_REVERSE)
                else:
                    stdscr.addstr(border_voffset_top, border_hoffset_left, back)
                stdscr.addstr(border_voffset_top, border_hoffset_left + len(back), "|")

                # Title line
                title = f" ERROR"
                stdscr.addstr(border_voffset_top, border_hoffset_left + len(back) + 1, title[:width - len(back) - 1]) # Title info
                stdscr.addstr(border_voffset_top + 1, border_hoffset_left, "—" * width) # Title delimiter

                # Status line
                status = f"Error: invalid input was entered"
                stdscr.addstr(border_voffset_top + height - status_voffset, border_hoffset_left, "—" * width) # Status delimiter
                stdscr.addstr(border_voffset_top + height - status_voffset + 1, border_hoffset_left, status[:width]) # Status info

                stdscr.refresh()
                
                # Handle input
                key = stdscr.getch()
                
                if key == -1:  # No input (timeout)
                    continue
                elif key == ord('q') or key == ord('Q'):
                    break
                elif key == curses.KEY_MOUSE:
                    try:
                        _, mx, my, _, bstate = curses.getmouse()

                        if bstate & curses.BUTTON1_PRESSED:
                            # Pressed back button
                            if border_voffset_top == my and border_hoffset_left <= mx < border_hoffset_left + len(back):
                                back_button_pressed = True
                            else:
                                back_button_pressed = False
                            
                        elif bstate & curses.BUTTON1_RELEASED:
                            # Clicked back button
                            if border_voffset_top == my and border_hoffset_left <= mx < border_hoffset_left + len(back):
                                if back_button_pressed:
                                    break
                            
                            back_button_pressed = False

                    except curses.error:
                        pass

####################################################################################################
#                                               MAIN                                               #
####################################################################################################

# Main function
if __name__ == "__main__":
    if len(sys.argv) >= 2:
        current_screen = Screen.REPORT
        filename = sys.argv[1]
    else:
        current_screen = Screen.MENU
        filename = ""
    
    curses.wrapper(main, filename, current_screen)
