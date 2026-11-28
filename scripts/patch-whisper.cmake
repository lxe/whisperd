# Eliminates the redundant second 32-layer encoder pass in whisper_full_with_state()
# when language="auto" already encoded seek=0 during whisper_lang_auto_detect_internal().
# Output is bit-for-bit identical; saves ~20 ms on CUDA and ~30-50 ms on Vulkan/CPU.

set(WHISPER_CPP "${CMAKE_CURRENT_LIST_DIR}/../build_whisper_target")
if(DEFINED WHISPER_SRC_FILE)
  set(WHISPER_CPP "${WHISPER_SRC_FILE}")
endif()

if(NOT EXISTS "${WHISPER_CPP}")
  message(FATAL_ERROR "whisper.cpp not found at ${WHISPER_CPP}")
endif()

file(READ "${WHISPER_CPP}" CONTENT)

string(FIND "${CONTENT}" "bool auto_encoded_seek0 = false;" ALREADY_PATCHED)
if(NOT ALREADY_PATCHED EQUAL -1)
  return()
endif()

set(NEEDLE_1 "    // auto-detect language if not specified\n    if (params.language == nullptr || strlen(params.language) == 0 || strcmp(params.language, \"auto\") == 0 || params.detect_language) {")
set(REPLACE_1 "    // auto-detect language if not specified\n    bool auto_encoded_seek0 = false;\n    if (params.language == nullptr || strlen(params.language) == 0 || strcmp(params.language, \"auto\") == 0 || params.detect_language) {")

set(NEEDLE_2 "        state->lang_id = lang_id;\n        params.language = whisper_lang_str(lang_id);")
set(REPLACE_2 "        state->lang_id = lang_id;\n        params.language = whisper_lang_str(lang_id);\n        auto_encoded_seek0 = (params.audio_ctx == 0);")

set(NEEDLE_3 "        // encode audio features starting at offset seek\n        if (!whisper_encode_internal(*ctx, *state, seek, params.n_threads, params.abort_callback, params.abort_callback_user_data)) {")
set(REPLACE_3 "        // encode audio features starting at offset seek (reuse seek=0 features already encoded during auto-detect)\n        const bool reuse_enc = auto_encoded_seek0 && seek == 0 && params.audio_ctx == 0;\n        auto_encoded_seek0 = false;\n        if (!reuse_enc && !whisper_encode_internal(*ctx, *state, seek, params.n_threads, params.abort_callback, params.abort_callback_user_data)) {")

string(FIND "${CONTENT}" "${NEEDLE_1}" P1)
string(FIND "${CONTENT}" "${NEEDLE_2}" P2)
string(FIND "${CONTENT}" "${NEEDLE_3}" P3)

if(P1 EQUAL -1 OR P2 EQUAL -1 OR P3 EQUAL -1)
  message(WARNING "whisperd: could not apply double-encode patch (upstream whisper.cpp changed); continuing unpatched.")
  return()
endif()

string(REPLACE "${NEEDLE_1}" "${REPLACE_1}" CONTENT "${CONTENT}")
string(REPLACE "${NEEDLE_2}" "${REPLACE_2}" CONTENT "${CONTENT}")
string(REPLACE "${NEEDLE_3}" "${REPLACE_3}" CONTENT "${CONTENT}")
file(WRITE "${WHISPER_CPP}" "${CONTENT}")
message(STATUS "whisperd: patched whisper.cpp to eliminate double-encode on language=auto")
