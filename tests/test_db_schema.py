from tools.db_schema import introspect


def test_introspect_tables_pks_fks_samples(enterprise_db):
    schema = introspect(enterprise_db, sample_rows=2)
    assert set(schema.tables) == {"employees", "creators", "payouts", "audit_notes"}

    payouts = schema.tables["payouts"]
    assert payouts.pk_columns == ["payout_id"]
    assert ("approved_by", "employees", "emp_id") in payouts.foreign_keys
    assert ("creator_id", "creators", "creator_id") in payouts.foreign_keys
    assert len(payouts.sample_rows) == 2


def test_table_without_pk_falls_back_to_rowid(enterprise_db):
    assert introspect(enterprise_db).tables["audit_notes"].citation_keys == ["rowid"]


def test_prompt_mentions_keys_and_fks(enterprise_db):
    prompt = introspect(enterprise_db).to_prompt()
    assert "TABLE payouts (row key for citations: payout_id)" in prompt
    assert "FK: approved_by -> employees.emp_id" in prompt
    assert "PAY-0001" in prompt
