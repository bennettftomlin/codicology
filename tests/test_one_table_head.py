"""A table has one head (Tasks, Skills, and Institutions, Table 7.2: Amazon
refused a table with two, and the book lost its reflowable layout)."""
from codicology.assemble import one_table_head


def test_a_second_head_becomes_rows_of_the_body():
    t = ("<table><thead><tr><th>Panel A</th></tr></thead><tbody><tr><td>1</td></tr></tbody>"
         "<thead><tr><th>Panel B</th></tr></thead><tbody><tr><td>2</td></tr></tbody></table>")
    got = one_table_head("<p>x</p>" + t)
    assert got.count("<thead") == 1 and got.count("</thead>") == 1
    assert got.count("<tbody>") == 3 and got.count("</tbody>") == 3
    assert "<th>Panel B</th>" in got and got.startswith("<p>x</p>")
    assert got.index("<thead>") < got.index("<tbody>")


def test_a_table_with_one_head_is_left_as_it_is():
    t = "<table><thead><tr><th>a</th></tr></thead><tbody><tr><td>1</td></tr></tbody></table>"
    assert one_table_head(t) == t
    assert one_table_head("<p>no table</p>") == "<p>no table</p>"


def test_tables_on_one_page_are_mended_each_on_its_own():
    one = "<table><thead><tr><th>a</th></tr></thead><tbody><tr><td>1</td></tr></tbody></table>"
    two = ("<table><thead><tr><th>b</th></tr></thead><tbody><tr><td>2</td></tr></tbody>"
           "<thead><tr><th>c</th></tr></thead></table>")
    got = one_table_head(one + two)
    assert got.startswith(one)
    assert got[len(one):].count("<thead") == 1
