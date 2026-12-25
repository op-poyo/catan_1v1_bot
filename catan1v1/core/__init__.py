"""Our own 1v1 Catan engine and tree search (``core.cpp``), with Python wrappers.

``engine`` mirrors the game/batch API the rest of the code uses, ``search`` the batched Gumbel search and
``belief`` the dev-card VP odds. The C++ library is compiled on first import if it isn't there yet.
"""
