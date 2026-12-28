import unittest

from analysis.tactics import tictactoe as ttt


class TicTacToe(unittest.TestCase):
    def test_lab_position_best_move_is_index_6(self):
        b = ttt.parse("XOX OX. ..O")
        for ab in (False, True):
            move, value, nodes = ttt.best_move(list(b), "X", ab)
            self.assertEqual((move, value), (6, 1))
        self.assertEqual(ttt.best_move(list(b), "X", False)[2], 11)
        self.assertEqual(ttt.best_move(list(b), "X", True)[2], 11)

    def test_empty_board_is_a_draw_with_lab_node_counts(self):
        # The lab counts nodes below the root, i.e. through best_move over the 9 root moves.
        _, v1, n1 = ttt.best_move(["."] * 9, "X", use_alphabeta=False)
        _, v2, n2 = ttt.best_move(["."] * 9, "X", use_alphabeta=True)
        self.assertEqual((v1, v2), (0, 0))
        self.assertEqual(n1, 549945)
        self.assertEqual(n2, 30709)

    def test_self_play_is_a_draw(self):
        board, win = ttt.self_play()
        self.assertIsNone(win)
        self.assertNotIn(".", board)

    def test_centre_first_ordering_prunes_more(self):
        order = [4, 0, 2, 6, 8, 1, 3, 5, 7]
        s = {"nodes": 0}
        self.assertEqual(ttt.alphabeta(["."] * 9, "X", s, order=order), 0)
        self.assertLess(s["nodes"], 30709)


if __name__ == "__main__":
    unittest.main()
