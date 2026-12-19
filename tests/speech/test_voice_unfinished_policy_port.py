from speech.voice.live_policy import voice_live_turn_note


def test_unfinished_request_note_preserves_completed_work():
    note = voice_live_turn_note('User: synthetic request')
    assert 'Earlier request not finished:' in note
    assert 'do both' in note
    assert 'do not redo any part that already ran' in note
    assert 'User: synthetic request' in note
